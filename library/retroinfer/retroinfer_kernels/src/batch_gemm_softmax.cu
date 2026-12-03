#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <type_traits>

#include "cutlass/arch/memory.h"
#include "cutlass/arch/memory_sm80.h"
#include "cutlass/cutlass.h"
#include "cutlass/tensor_ref.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/threadblock/epilogue_visitor_with_softmax.h"
#include "cutlass/epilogue/threadblock/epilogue_with_visitor.h"
#include "cutlass/gemm/device/default_gemm_configuration.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/gemm/kernel/default_gemm.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/reduction/kernel/reduce_softmax_final.h"

// A named namespace avoids NVCC host-stub ambiguity with CUTE's anonymous namespace.
namespace gemm_softmax {

using namespace cutlass;

template <typename Iterator>
struct StatisticsIterator : Iterator {
  using Iterator::Iterator;
  CUTLASS_DEVICE void store(typename Iterator::Fragment const &) {}
};

template <typename Input, typename Operation>
struct RoundedScaling : Operation {
  using Operation::Operation;
  using Operation::operator();

  CUTLASS_HOST_DEVICE
  typename Operation::FragmentOutput operator()(
      typename Operation::FragmentAccumulator const &accum) const {
    cutlass::NumericArrayConverter<Input, float, Operation::kCount> round;
    cutlass::NumericArrayConverter<float, Input, Operation::kCount> restore;
    return restore(round(Operation::operator()(accum)));
  }
};

// Preserve the old half-rounded selection statistics, but retain raw FP32 logits
// for estimation. The statistics iterator never writes a rounded intermediate.
template <typename Shape, int Threads, typename Iterator, typename Accumulator,
          typename Norm, typename Sum, typename Compute, typename Operation,
          typename Input>
class LogitsSoftmaxVisitor
    : public cutlass::epilogue::threadblock::EpilogueVisitorSoftmax<
          Shape, Threads, StatisticsIterator<Iterator>, Accumulator, Norm, Sum,
          Compute, RoundedScaling<Input, Operation>> {
  using Base = cutlass::epilogue::threadblock::EpilogueVisitorSoftmax<
      Shape, Threads, StatisticsIterator<Iterator>, Accumulator, Norm, Sum,
      Compute, RoundedScaling<Input, Operation>>;
  Iterator raw_iterator_;
  typename Iterator::Fragment raw_fragment_;
  int64_t batch_stride_;
  float alpha_;

public:
  using Params = typename Base::Params;
  using SharedStorage = typename Base::SharedStorage;
  using AccumulatorFragment = typename Base::AccumulatorFragment;

  CUTLASS_DEVICE
  LogitsSoftmaxVisitor(
      Params const &params, SharedStorage &storage,
      cutlass::MatrixCoord const &problem, int thread, int warp, int lane,
      typename Iterator::Params params_C, typename Iterator::Params params_D,
      float *ptr_C, float *ptr_D, Norm *ptr_Max, Sum *ptr_Sum,
      cutlass::MatrixCoord const &block_offset, int column_offset)
      : Base(params, storage, problem, thread, warp, lane, params_C, params_D,
             ptr_C, ptr_D, ptr_Max, ptr_Sum, block_offset, column_offset),
        raw_iterator_(params_D, ptr_D, problem, thread, block_offset),
        batch_stride_(params.batch_stride_D),
        alpha_(params.elementwise.alpha) {}

  CUTLASS_DEVICE
  void set_batch_index(int batch) {
    Base::set_batch_index(batch);
    raw_iterator_.add_pointer_offset(batch * batch_stride_);
  }

  CUTLASS_DEVICE
  void begin_step(int step) {
    Base::begin_step(step);
    raw_fragment_.clear();
  }

  CUTLASS_DEVICE
  void visit(int iteration, int row, int column, int fragment,
             AccumulatorFragment const &accum) {
    Base::visit(iteration, row, column, fragment, accum);
    using Vector = cutlass::Array<float, Iterator::kElementsPerAccess>;
    auto &raw = reinterpret_cast<Vector *>(&raw_fragment_)[fragment];
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < Iterator::kElementsPerAccess; ++i) {
      raw[i] = alpha_ * accum[i];
    }
  }

  CUTLASS_DEVICE
  void end_step(int step) {
    Base::end_step(step);
    raw_iterator_.store(raw_fragment_);
    ++raw_iterator_;
  }
};

template <typename Mma_,      ///! Threadblock-scoped matrix multiply-accumulate
          typename Epilogue_, ///! Epilogue
          typename ThreadblockSwizzle_ ///! Threadblock swizzling function
          >
struct BatchGemmWithEpilogueVisitor {
public:
  using Mma = Mma_;
  using Epilogue = Epilogue_;
  using EpilogueVisitor = typename Epilogue::Visitor;
  using ThreadblockSwizzle = ThreadblockSwizzle_;

  using ElementA = typename Mma::IteratorA::Element;
  using LayoutA = typename Mma::IteratorA::Layout;
  using TensorRefA = TensorRef<ElementA, LayoutA>;

  using ElementB = typename Mma::IteratorB::Element;
  using LayoutB = typename Mma::IteratorB::Layout;
  using TensorRefB = TensorRef<ElementB, LayoutB>;

  using ElementC = typename EpilogueVisitor::ElementOutput;
  using LayoutC = typename Epilogue::Layout;
  using TensorRefC = TensorRef<ElementC, LayoutC>;

  using ThreadblockShape = typename Mma::Shape;

  using ElementNorm = typename EpilogueVisitor::ElementNorm;
  using ElementSum = typename EpilogueVisitor::ElementSum;

  /// Warp count (concept: GemmShape)
  using WarpCount = typename Mma::WarpCount;
  static int const kThreadCount = 32 * WarpCount::kCount;

  //
  // Structures
  //

  /// Argument structure
  struct Arguments {

    //
    // Data members
    //

    cutlass::gemm::GemmCoord problem_size;
    int batch_count;

    TensorRefA ref_A;
    TensorRefB ref_B;
    TensorRefC ref_D;

    ElementNorm *ptr_Max;
    ElementSum *ptr_Sum;

    int64_t batch_stride_A;
    int64_t batch_stride_B;

    typename EpilogueVisitor::Arguments epilogue_visitor;

    //
    // Methods
    //

    Arguments() : batch_count(1) {}

    /// constructs an arguments structure
    Arguments(cutlass::gemm::GemmCoord problem_size_, int batch_count_,
              TensorRefA ref_A_, TensorRefB ref_B_, TensorRefC ref_D_, ElementNorm *ptr_Max_,
              ElementSum *ptr_Sum_, int64_t batch_stride_A_,
              int64_t batch_stride_B_,
              typename EpilogueVisitor::Arguments epilogue_visitor_)
        : problem_size(problem_size_), batch_count(batch_count_),
          ref_A(ref_A_), ref_B(ref_B_), ref_D(ref_D_),
          ptr_Max(ptr_Max_), ptr_Sum(ptr_Sum_), batch_stride_A(batch_stride_A_),
          batch_stride_B(batch_stride_B_), epilogue_visitor(epilogue_visitor_) {

    }
  };

  //
  // Structure for precomputing values in host memory and passing to kernels
  //

  /// Parameters structure
  struct Params {

    cutlass::gemm::GemmCoord problem_size;
    cutlass::gemm::GemmCoord grid_tiled_shape;
    int swizzle_log_tile;

    typename Mma::IteratorA::Params params_A;
    typename Mma::IteratorB::Params params_B;
    typename EpilogueVisitor::OutputTileIterator::Params params_D;

    ElementA *ptr_A;
    ElementB *ptr_B;
    ElementC *ptr_D;

    ElementNorm *ptr_Max;
    ElementSum *ptr_Sum;

    int64_t batch_stride_A;
    int64_t batch_stride_B;

    typename EpilogueVisitor::Params epilogue_visitor;

    //
    // Methods
    //

    CUTLASS_HOST_DEVICE
    Params()
        : swizzle_log_tile(0), params_A(0), params_B(0), params_D(0), ptr_A(nullptr),
          ptr_B(nullptr), ptr_D(nullptr), ptr_Max(nullptr),
          ptr_Sum(nullptr), batch_stride_A(0), batch_stride_B(0) {}

    Params(Arguments const &args)
        : problem_size(args.problem_size), swizzle_log_tile(0),
          params_A(args.ref_A.layout()), params_B(args.ref_B.layout()),
          params_D(args.ref_D.layout()), ptr_A(args.ref_A.data()),
          ptr_B(args.ref_B.data()),
          ptr_D(args.ref_D.data()), ptr_Max(args.ptr_Max),
          ptr_Sum(args.ptr_Sum), batch_stride_A(args.batch_stride_A),
          batch_stride_B(args.batch_stride_B),
          epilogue_visitor(args.epilogue_visitor) {

      ThreadblockSwizzle threadblock_swizzle;

      grid_tiled_shape = threadblock_swizzle.get_tiled_shape(
          args.problem_size,
          {ThreadblockShape::kM, ThreadblockShape::kN, ThreadblockShape::kK},
          args.batch_count);

      swizzle_log_tile = threadblock_swizzle.get_log_tile(grid_tiled_shape);
    }
  };

  /// Shared memory storage structure
  union SharedStorage {

    typename Mma::SharedStorage main_loop;

    struct {
      typename Epilogue::SharedStorage epilogue;
      typename EpilogueVisitor::SharedStorage visitor;
    } epilogue;
  };

public:
  //
  // Methods
  //

  CUTLASS_DEVICE
  BatchGemmWithEpilogueVisitor() {}

  /// Executes one GEMM
  CUTLASS_DEVICE
  void operator()(Params const &params, SharedStorage &shared_storage) {

    // Compute threadblock location
    ThreadblockSwizzle threadblock_swizzle;

    cutlass::gemm::GemmCoord threadblock_tile_offset =
        threadblock_swizzle.get_tile_offset(params.swizzle_log_tile);

    // Early exit if CTA is out of range
    if (params.grid_tiled_shape.m() <= threadblock_tile_offset.m() ||
        params.grid_tiled_shape.n() <= threadblock_tile_offset.n()) {

      return;
    }

    ElementA *ptr_A = params.ptr_A + threadblock_tile_offset.k() * params.batch_stride_A;
    ElementB *ptr_B = params.ptr_B + threadblock_tile_offset.k() * params.batch_stride_B;

    // Compute initial location in logical coordinates
    cutlass::MatrixCoord tb_offset_A{
        threadblock_tile_offset.m() * Mma::Shape::kM,
        0,
    };

    cutlass::MatrixCoord tb_offset_B{0, threadblock_tile_offset.n() *
                                                   Mma::Shape::kN};

    // Compute position within threadblock
    int thread_idx = threadIdx.x;

    // Construct iterators to A and B operands
    typename Mma::IteratorA iterator_A(
        params.params_A, ptr_A, {params.problem_size.m(), params.problem_size.k()},
        thread_idx, tb_offset_A);

    typename Mma::IteratorB iterator_B(
        params.params_B, ptr_B, {params.problem_size.k(), params.problem_size.n()},
        thread_idx, tb_offset_B);

    // Broadcast the warp_id computed by lane 0 to ensure dependent code
    // is compiled as warp-uniform.
    int warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);

    int lane_idx = threadIdx.x % 32;

    //
    // Main loop
    //

    // Construct thread-scoped matrix multiply
    Mma mma(shared_storage.main_loop, thread_idx, warp_idx, lane_idx);

    typename Mma::FragmentC accumulators;

    accumulators.clear();

    // Compute threadblock-scoped matrix multiply-add
    int gemm_k_iterations =
        (params.problem_size.k() + Mma::Shape::kK - 1) / Mma::Shape::kK;

    // Compute threadblock-scoped matrix multiply-add
    mma(gemm_k_iterations, accumulators, iterator_A, iterator_B, accumulators);

    //
    // Masked tile iterators constructed from members
    //

    threadblock_tile_offset =
        threadblock_swizzle.get_tile_offset(params.swizzle_log_tile);

    // assume identity swizzle
    MatrixCoord threadblock_offset(threadblock_tile_offset.m() * Mma::Shape::kM,
                                   threadblock_tile_offset.n() *
                                       Mma::Shape::kN);

    //
    // Construct the epilogue visitor
    //

    EpilogueVisitor epilogue_visitor(
        params.epilogue_visitor, shared_storage.epilogue.visitor,
        params.problem_size.mn(), thread_idx, warp_idx, lane_idx,
        params.params_D, params.params_D, nullptr, params.ptr_D,
        params.ptr_Max, params.ptr_Sum, threadblock_offset,
        blockIdx.y * params.problem_size.m());

    epilogue_visitor.set_batch_index(threadblock_tile_offset.k());

    // Construct the epilogue
    Epilogue epilogue(shared_storage.epilogue.epilogue, thread_idx, warp_idx,
                      lane_idx);

    // Execute the epilogue operator to update the destination tensor.
    epilogue(epilogue_visitor, accumulators);
  }
};

// Fuse ApplySoftmax + group sum + mask kernels
// compute softmax from FP32 GEMM output D + Norm/InvSum, reduce over group_size, apply mask.
template<typename T>
__global__ void fused_softmax_reduce_mask_kernel(
    const float* __restrict__ D,       // [batch_count, m, n] — GEMM output (scaled)
    const float* __restrict__ Norm,    // [batch_count, ...] — final max per row, stride = batch_stride_NS
    const float* __restrict__ InvSum,  // [batch_count, ...] — final inv_sum per row, stride = batch_stride_NS
    T* __restrict__ Dist,              // [batch_count, n] — output
    const bool* __restrict__ Mask,     // [batch_count, n]
    float mask_value,
    int m,
    int n,
    int64_t batch_stride_D,            // m * n
    int64_t batch_stride_NS            // block_num * m
) {
    int batch = blockIdx.z;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) return;

    int64_t d_offset = static_cast<int64_t>(batch) * batch_stride_D;
    int64_t ns_offset = static_cast<int64_t>(batch) * batch_stride_NS;
    int64_t dist_offset = static_cast<int64_t>(batch) * n;

    float acc = 0.0f;
    for (int row = 0; row < m; ++row) {
        float d_val = float(T(D[d_offset + static_cast<int64_t>(row) * n + col]));
        float norm = Norm[ns_offset + row];
        float inv_sum = InvSum[ns_offset + row];
        acc += __expf(d_val - norm) * inv_sum;
    }

    Dist[dist_offset + col] = Mask[dist_offset + col] ? T(mask_value) : T(acc);
}

} // namespace gemm_softmax

// Batched FP16/BF16 GEMM producing FP32 centroid logits D and fused reduced/masked scores Dist.
void batch_gemm_softmax(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor D,
    torch::Tensor Norm,
    torch::Tensor Sum,
    torch::Tensor Dist,
    torch::Tensor Mask,
    int batch_count,
    int m,
    int n,
    int k,
    float alpha,
    float mask_value
) {
    using namespace gemm_softmax;
    TORCH_CHECK(D.scalar_type() == at::kFloat, "D must be float32");
    const c10::cuda::CUDAGuard guard(A.device());
    auto run = [&](auto input_type) {
        using T = decltype(input_type);
        /// GEMM types
        using ElementA = T;
        using ElementB = T;
        using ElementC = float;
        using ElementCompute = float;
        using ElementD = ElementC;
        /// Softmax types
        using ElementSoftmaxCompute = float;
        using ElementNorm = float;
        using ElementSum = float;

        using LayoutA = cutlass::layout::RowMajor;
        using LayoutB = cutlass::layout::ColumnMajor;

        static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;
        static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;

        using ThreadblockShape = cutlass::gemm::GemmShape<32, 256, 32>;
        using WarpShape = cutlass::gemm::GemmShape<32, 64, 32>;
        using InstructionShape = cutlass::gemm::GemmShape<16, 8, 16>;

        using OperatorClass = cutlass::arch::OpClassTensorOp;
        using ArchTag = cutlass::arch::Sm80;

        static int const kStages = 4;

        /// Linear scaling operator
        using EpilogueFunctorOp = cutlass::epilogue::thread::LinearCombination<
            ElementC,
            AlignmentA,
            ElementCompute,
            ElementCompute,
            cutlass::epilogue::thread::ScaleType::OnlyAlphaScaling
        >;

        using LayoutC = cutlass::layout::RowMajor;
        using ThreadblockSwizzle = cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle;
        using DefaultGemmKernel = typename cutlass::gemm::kernel::DefaultGemm<
            ElementA, LayoutA, AlignmentA, ElementB, LayoutB, AlignmentB, ElementC,
            LayoutC, ElementCompute, OperatorClass, ArchTag, ThreadblockShape,
            WarpShape, InstructionShape, EpilogueFunctorOp, ThreadblockSwizzle,
            kStages, true,
            typename cutlass::gemm::device::DefaultGemmConfiguration<
                OperatorClass, ArchTag, ElementA, ElementB, ElementC, ElementCompute>::Operator,
            cutlass::gemm::SharedMemoryClearOption::kNone>::GemmKernel;
        using OutputTileIterator = typename DefaultGemmKernel::Epilogue::OutputTileIterator;
        using EpilogueVisitor = LogitsSoftmaxVisitor<
            ThreadblockShape, DefaultGemmKernel::kThreadCount, OutputTileIterator,
            ElementCompute, ElementNorm, ElementSum, ElementSoftmaxCompute, EpilogueFunctorOp, T>;
        using Epilogue = typename cutlass::epilogue::threadblock::EpilogueWithVisitorFromExistingEpilogue<
            EpilogueVisitor, typename DefaultGemmKernel::Epilogue>::Epilogue;
        using GemmKernel = BatchGemmWithEpilogueVisitor<
            typename DefaultGemmKernel::Mma, Epilogue, ThreadblockSwizzle>;
        using FinalReductionKernel = cutlass::reduction::kernel::ApplySoftmaxFinalReduction<
            ElementNorm, ElementSum, ElementSoftmaxCompute, ThreadblockShape>;

        cutlass::gemm::GemmCoord problem = {m, n, k};

        int64_t lda = LayoutA::packed({problem.m(), problem.k()}).stride(0);
        int64_t ldb = LayoutB::packed({problem.k(), problem.n()}).stride(0);
        int64_t ldc = LayoutC::packed({problem.m(), problem.n()}).stride(0);

        int block_num = (n + ThreadblockShape::kN - 1) / ThreadblockShape::kN;
        int64_t batch_stride_D = static_cast<int64_t>(m) * n;
        int64_t batch_stride_NS = static_cast<int64_t>(block_num) * m;
        ElementNorm* norm_ptr = Norm.data_ptr<ElementNorm>();
        ElementSum* sum_ptr = Sum.data_ptr<ElementSum>();
        typename GemmKernel::Arguments args(
            problem, batch_count,
            {reinterpret_cast<ElementA *>(A.data_ptr()), lda},
            {reinterpret_cast<ElementB *>(B.data_ptr()), ldb},
            {reinterpret_cast<ElementD *>(D.data_ptr()), ldc},
            norm_ptr, sum_ptr, static_cast<int64_t>(m) * k, static_cast<int64_t>(k) * n,
            typename EpilogueVisitor::Arguments(
                {ElementCompute(alpha), ElementCompute(0.0f)},
                batch_stride_D, batch_stride_D, batch_stride_NS, batch_stride_NS)
        );
        typename GemmKernel::Params params(args);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();

        int gemm_smem_size = sizeof(typename GemmKernel::SharedStorage);
        if (gemm_smem_size >= (48 << 10)) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(cutlass::Kernel<GemmKernel>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, gemm_smem_size));
        }
        dim3 gemm_grid = ThreadblockSwizzle().get_grid_shape(params.grid_tiled_shape);
        cutlass::Kernel<GemmKernel><<<gemm_grid, GemmKernel::kThreadCount, gemm_smem_size, stream>>>(params);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        typename FinalReductionKernel::Arguments reduction_args(
            problem, norm_ptr, sum_ptr, batch_stride_NS, batch_stride_NS);
        typename FinalReductionKernel::Params reduction_params(reduction_args);
        int thread_per_block = 128;
        int block_per_row = (m + thread_per_block - 1) / thread_per_block;
        if (block_per_row < 4) {
            thread_per_block = 32;
            block_per_row = (m + thread_per_block - 1) / thread_per_block;
        }
        dim3 reduction_grid(block_per_row, 1, batch_count);
        cutlass::Kernel<FinalReductionKernel>
            <<<reduction_grid, thread_per_block, sizeof(typename FinalReductionKernel::SharedStorage), stream>>>(
                reduction_params);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        constexpr int kThreads = 256;
        int blocks_n = (n + kThreads - 1) / kThreads;
        dim3 grid(blocks_n, 1, batch_count);
        dim3 block(kThreads, 1, 1);

        fused_softmax_reduce_mask_kernel<T><<<grid, block, 0, stream>>>(
            D.data_ptr<float>(),
            norm_ptr,
            sum_ptr,
            reinterpret_cast<T*>(Dist.data_ptr()),
            Mask.data_ptr<bool>(),
            mask_value,
            m, n,
            batch_stride_D,
            batch_stride_NS
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (A.dtype() == torch::kBFloat16) {
        run(cutlass::bfloat16_t{});
    } else if (A.dtype() == torch::kFloat16) {
        run(cutlass::half_t{});
    } else {
        TORCH_CHECK(false, "Only BFloat16 and Float16 dtypes are supported");
    }
}


namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("batch_gemm_softmax", &batch_gemm_softmax, "Batch GEMM Softmax (CUDA)",
        py::arg("A"), py::arg("B"), py::arg("D"),
        py::arg("Norm"), py::arg("Sum"), py::arg("Dist"), py::arg("Mask"),
        py::arg("batch_count"), py::arg("m"), py::arg("n"), py::arg("k"),
        py::arg("alpha") = 1.0f,
        py::arg("mask_value") = -1.0f
    );
}