#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include <c10/cuda/CUDAGuard.h>

#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>

#define CHUNK_SIZE 8        // number of vectors for one chunk
#define DATA_BYTES 2        // input data type, 2 use bf16/fp16, 4 use fp32
#define PTYPE int2          // int4 for 16 Bytes, int2 for 8 Bytes

#include "copy_kernel.cuh"


// reorganize keys, values into clusters
void reorganize_vectors(
    torch::Tensor& key_src,         // input, shape (groups, src_num_vectors, dim)
    torch::Tensor& key_dst,         // output, shape (groups, dst_num_vectors, dim)
    torch::Tensor& value_src,       // input, shape (groups, src_num_vectors, dim)
    torch::Tensor& value_dst,       // output, shape (groups, dst_num_vectors, dim)

    torch::Tensor& src_offsets,     // input, shape (groups, copy_cluster_num, max_cluster_size)
    torch::Tensor& dst_cumsum,      // input, shape (groups, n_centroids)

    int groups,
    int copy_start                  // start cluster id to copy
) {
    const c10::cuda::CUDAGuard guard(key_src.device());
    const int blockSize = BLOCK_SIZE_CP;
    int copy_cluster_num = src_offsets.size(-2);
    int max_cluster_size = src_offsets.size(-1);
    int n_centroids = dst_cumsum.size(-1);
    int src_length = key_src.size(-2);
    int dst_length = key_dst.size(-2);

    // each cluster is divided into tiles of size INDEX_BUFFER_SIZE_CP
    int tiles_per_cluster = std::max(1, (max_cluster_size + INDEX_BUFFER_SIZE_CP - 1) / INDEX_BUFFER_SIZE_CP);
    // more blocks and fewer shared memory per block
    const int numBlocks = groups * copy_cluster_num * tiles_per_cluster;
    const int maxSMBytes = std::min(max_cluster_size, INDEX_BUFFER_SIZE_CP) * sizeof(int);

    if (copy_cluster_num == 0) return;

    PTYPE* key_src_ptr;
    PTYPE* key_dst_ptr;
    PTYPE* value_src_ptr;
    PTYPE* value_dst_ptr;

#if DATA_BYTES == 4
    key_src_ptr = reinterpret_cast<PTYPE*>(key_src.data_ptr<float>());
    key_dst_ptr = reinterpret_cast<PTYPE*>(key_dst.data_ptr<float>());
    value_src_ptr = reinterpret_cast<PTYPE*>(value_src.data_ptr<float>());
    value_dst_ptr = reinterpret_cast<PTYPE*>(value_dst.data_ptr<float>());
#else
    if (key_src.dtype() == torch::kFloat16) {     // fp16
        key_src_ptr = reinterpret_cast<PTYPE*>(key_src.data_ptr<at::Half>());
        key_dst_ptr = reinterpret_cast<PTYPE*>(key_dst.data_ptr<at::Half>());
        value_src_ptr = reinterpret_cast<PTYPE*>(value_src.data_ptr<at::Half>());
        value_dst_ptr = reinterpret_cast<PTYPE*>(value_dst.data_ptr<at::Half>());
    } else {    // bf16
        key_src_ptr = reinterpret_cast<PTYPE*>(key_src.data_ptr<at::BFloat16>());
        key_dst_ptr = reinterpret_cast<PTYPE*>(key_dst.data_ptr<at::BFloat16>());
        value_src_ptr = reinterpret_cast<PTYPE*>(value_src.data_ptr<at::BFloat16>());
        value_dst_ptr = reinterpret_cast<PTYPE*>(value_dst.data_ptr<at::BFloat16>());
    }
#endif

    int* src_offsets_ptr = reinterpret_cast<int*>(src_offsets.data_ptr<int>());
    int* dst_cumsum_ptr = reinterpret_cast<int*>(dst_cumsum.data_ptr<int>());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    gather_copy_append<PTYPE><<<numBlocks, blockSize, maxSMBytes, stream>>>(
        key_src_ptr,
        key_dst_ptr,
        value_src_ptr,
        value_dst_ptr,
        src_length * DIM,
        dst_length * DIM,
        src_offsets_ptr,
        dst_cumsum_ptr,
        copy_cluster_num,
        max_cluster_size,
        n_centroids,
        copy_start);
}


// select source page indices from gpu clustered KV (without copying the KV data)
void select_cluster_pages(
    torch::Tensor& indices,       // input, shape (groups, selected_clusters)
    torch::Tensor& offsets,       // input, shape (groups, n_centroids+1), leading-zero prefix sums
    int nprobe,
    torch::Tensor& page_ids,      // output, vector-level source offsets, shape (groups, capacity)
    torch::Tensor& page_sizes,    // output, valid vectors per page, shape (groups, capacity)
    torch::Tensor& page_counts    // output, valid pages per group, shape (groups,)
) {
    const c10::cuda::CUDAGuard guard(indices.device());
    const int blockSize = 256;    // metadata only
    const int numBlocks = indices.size(0);
    int capacity = page_ids.size(1);

    int64_t* indices_ptr = reinterpret_cast<int64_t*>(indices.data_ptr<int64_t>());
    int* offsets_ptr = reinterpret_cast<int*>(offsets.data_ptr<int>());
    int* page_ids_ptr = reinterpret_cast<int*>(page_ids.data_ptr<int>());
    int* page_sizes_ptr = reinterpret_cast<int*>(page_sizes.data_ptr<int>());
    int* page_counts_ptr = reinterpret_cast<int*>(page_counts.data_ptr<int>());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    select_cluster_pages_kernel<<<numBlocks, blockSize, 0, stream>>>(
        indices_ptr, indices.stride(0), offsets_ptr, offsets.stride(0),
        nprobe, capacity, page_ids_ptr, page_sizes_ptr, page_counts_ptr);
}


namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("reorganize_vectors", &reorganize_vectors, "Reorganize keys, values into clusters (CUDA)",
          py::arg("key_src"), py::arg("key_dst"), py::arg("value_src"), py::arg("value_dst"),
          py::arg("src_offsets"), py::arg("dst_cumsum"),
          py::arg("groups"), py::arg("copy_start"));

    m.def("select_cluster_pages", &select_cluster_pages, "Select source pages from clustered KV (CUDA)",
          py::arg("indices"), py::arg("offsets"), py::arg("nprobe"),
          py::arg("page_ids"), py::arg("page_sizes"), py::arg("page_counts"));
}
