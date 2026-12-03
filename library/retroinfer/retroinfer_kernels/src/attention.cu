#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int kHeadDim = 128;
constexpr int kPage = 8;
constexpr int kMaxSplits = 64;
constexpr int kHeads = 8, kWarps = 4, kRows = 16;
constexpr int kBlockRows = kWarps * kRows;

struct DecodeParams {
    const void* q;
    const void *steady_k, *steady_v, *host_k, *host_v;
    void *cache_k, *cache_v;
    const float* logits;
    const void *centroid_v, *cluster_sizes, *sigma;
    const int64_t* cluster_ids;
    const int *hit_ids, *hit_sizes, *hit_counts;
    const int *miss_ids, *miss_sizes, *miss_counts;
    const int *update_ids, *update_counts, *lengths;
    void *admission_k, *admission_v, *out;
    float* partials;
    int groups, heads, parts;
    int steady_stride, host_stride, cache_pages, capacity, admission_pages;
    int centroids, selected, nprobe, copy_blocks;
    bool host_mapped;
    int64_t cluster_id_stride;
    float scale;
};

template <typename T>
__device__ __forceinline__ float as_float(T value) {
    if constexpr (std::is_same_v<T, __half>) {
        return __half2float(value);
    } else {
        return __bfloat162float(value);
    }
}

template <typename T>
__device__ __forceinline__ T as_scalar(float value) {
    if constexpr (std::is_same_v<T, __half>) {
        return __float2half_rn(value);
    } else {
        return __float2bfloat16_rn(value);
    }
}

__device__ __forceinline__ int swizzle(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ int64_t partial_offset(const DecodeParams& p, int group, int part, int head) {
    return ((int64_t(group) * p.parts + part) * p.heads + head) * (kHeadDim + 4);
}

template <typename T>
struct alignas(16) WarpTile {
    T k[kRows][kHeadDim], v[kRows][kHeadDim];
    T prob[2][kRows][kHeads];
    const T* src_k[kRows];
    const T* src_v[kRows];
};

template <bool Streaming, typename T>
__device__ __forceinline__ void load_rows(WarpTile<T>& tile, int lane) {
    auto copy = [](void* dst, const void* src, bool valid) {
        const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
        if constexpr (Streaming) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(address), "l"(src), "r"(valid ? 16 : 0) : "memory");
        } else {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(address), "l"(src), "r"(valid ? 16 : 0) : "memory");
        }
    };
    // A half warp transfers one 128-element vector.
    #pragma unroll
    for (int row = lane / 16; row < kRows; row += 2) {
        const int d = (lane % 16) * 8;
        const int sd = swizzle(row, d);
        const T* k = tile.src_k[row];
        const T* v = tile.src_v[row];
        copy(&tile.k[row][sd], k ? k + d : nullptr, k != nullptr);
        copy(&tile.v[row][sd], v ? v + d : nullptr, v != nullptr);
    }
}

// Four 8x8 quadrants of a 16x16 SM80 matrix operand, optionally transposed.
template <bool Transpose, typename T>
__device__ __forceinline__ uint4 load_matrix(const T* ptr) {
    uint4 a;
    unsigned addr = __cvta_generic_to_shared(ptr);
    if constexpr (Transpose) {
        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr) : "memory");
    } else {
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr) : "memory");
    }
    return a;
}

template <typename T>
__device__ __forceinline__ void mma(float4& c, uint4 a, uint2 b) {
    if constexpr (std::is_same_v<T, __half>) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
            : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
            : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
    }
}

struct WarpPartial {
    float value[kHeads][kHeadDim];
    float maximum[kHeads], denom[kHeads];
};

template <typename T, bool Direct>
__global__ __launch_bounds__(kWarps * 32) void decode_partials(DecodeParams p) {
    __shared__ union { WarpTile<T> tiles[kWarps]; WarpPartial partial[kWarps]; } smem;
    // Pad by 8 elements (4 banks) so lane 0..31 read q_sq_smem[quad][2*t] with zero bank conflicts.
    __shared__ T q_sq_smem[kHeads][kHeadDim + 8];
    __shared__ float q_sq_scale[kHeads];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int quad = lane / 4, t = lane % 4;
    const int head_tiles = (p.heads + kHeads - 1) / kHeads;
    const int first_head = blockIdx.x % head_tiles * kHeads;
    const int part = blockIdx.x / head_tiles % p.parts;
    const int group = blockIdx.x / head_tiles / p.parts;
    const int head_count = min(kHeads, p.heads - first_head);
    const T* query = static_cast<const T*>(p.q) + int64_t(group) * p.heads * kHeadDim;
    const int length = *p.lengths;
    const int hits = p.hit_counts[group];
    const int misses = p.miss_counts[group];
    const int updates = p.update_counts[group];
    // No hit readers can race an eviction in this group, even when several tiles read its host pages.
    const bool cache_write = Direct || !hits;
    T* write_k = static_cast<T*>(cache_write ? p.cache_k : p.admission_k);
    T* write_v = static_cast<T*>(cache_write ? p.cache_v : p.admission_v);
    const int64_t write_base = int64_t(group) * (cache_write ? p.cache_pages : p.admission_pages);
    const int static_slots = (length + kPage - 1) / kPage * kPage;
    const int real_slots = static_slots + (hits + misses) * kPage;
    const int rows = real_slots + p.selected - p.nprobe;
    // Each warp processes 16 tokens or cluster representatives for up to eight query heads, then computes V^T P.
    uint2 q[kHeadDim / 16] = {};
    if (quad < head_count) {
        const T* row = query + (first_head + quad) * kHeadDim + 2 * t;
        #pragma unroll
        for (int i = 0; i < kHeadDim / 16; ++i) {
            q[i] = make_uint2(*reinterpret_cast<const unsigned*>(row + i * 16),
                              *reinterpret_cast<const unsigned*>(row + i * 16 + 8));
        }
    }
    float maximum[2] = {-INFINITY, -INFINITY}, denom[2] = {};
    constexpr float residual_scale = std::is_same_v<T, __half> ? 0x1p24f : 1.0f;
    float4 output[kHeadDim / 16] = {};
    WarpTile<T>& tile = smem.tiles[warp];
    const int64_t blocks = (int64_t(rows) + kBlockRows - 1) / kBlockRows;
    const int begin = blocks * part / p.parts, end = blocks * (part + 1) / p.parts;
    // Only splits with estimated clusters need per-head squared queries.
    if (rows > real_slots && begin < end && int64_t(end) * kBlockRows > real_slots) {
        for (int h = warp; h < head_count; h += kWarps) {
            const T* qrow = query + (first_head + h) * kHeadDim;
            float vals[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) vals[k] = as_float(qrow[lane + k * 32]);

            float inv_scale = 1.f;
            if constexpr (std::is_same_v<T, __half>) {
                // Scale down large FP16 queries before squaring so (q/s)^2 <= 16384 never overflows.
                float max_abs = 0.f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) max_abs = fmaxf(max_abs, fabsf(vals[k]));
                #pragma unroll
                for (int step = 16; step >= 1; step /= 2) {
                    max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffff, max_abs, step));
                }
                const float s = fmaxf(1.f, max_abs * (1.f / 128.f));
                inv_scale = 1.f / s;
                if (lane == 0) q_sq_scale[h] = s * s;
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float vs = vals[k] * inv_scale;
                q_sq_smem[h][lane + k * 32] = as_scalar<T>(vs * vs);
            }
        }
        __syncthreads();
    }
    for (int block = begin; block < end; ++block) {
        const int first = block * kBlockRows + warp * kRows;
        struct Row {
            const T *k = nullptr, *v = nullptr;
            int cluster = -1, admission = -1;
            float mass = 0.f;
        } r[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = quad + 8 * i;
            const int token = first + row;
            const int64_t meta = int64_t(group) * p.capacity;
            Row& src = r[i];
            if (token < length) {
                const int64_t offset = int64_t(group) * p.steady_stride + token;
                src.mass = 1.f;
                src.k = static_cast<const T*>(p.steady_k) + offset * kHeadDim;
                src.v = static_cast<const T*>(p.steady_v) + offset * kHeadDim;
            } else if (token >= static_slots && token < real_slots) {
                int page = (token - static_slots) / kPage;
                const int slot = token % kPage;
                if (page >= hits) {
                    page -= hits;
                    if (slot < p.miss_sizes[meta + page]) {
                        const int64_t offset = (int64_t(group) * p.host_stride + p.miss_ids[meta + page] + slot) * kHeadDim;
                        src.k = static_cast<const T*>(p.host_k) + offset;
                        src.v = static_cast<const T*>(p.host_v) + offset;
                        src.admission = page < updates ? page * kPage + slot : -1;
                    }
                } else if (slot < p.hit_sizes[meta + page]) {
                    const int64_t offset = ((int64_t(group) * p.cache_pages + p.hit_ids[meta + page]) * kPage + slot) * kHeadDim;
                    src.k = static_cast<const T*>(p.cache_k) + offset;
                    src.v = static_cast<const T*>(p.cache_v) + offset;
                }
                src.mass = src.k ? 1.f : 0.f;
            } else if (token >= real_slots && token < rows) {
                const int id = p.cluster_ids[int64_t(group) * p.cluster_id_stride + p.nprobe + token - real_slots];
                const int64_t index = int64_t(group) * p.centroids + id;
                // Issue sigma/centroid_v cp.async without stalling on cluster_sizes; mass is checked after wait.
                src.cluster = id;
                src.k = static_cast<const T*>(p.sigma) + index * kHeadDim;
                src.v = static_cast<const T*>(p.centroid_v) + index * kHeadDim;
                src.mass = 1.f;
            }
            if (t == 0) {
                tile.src_k[row] = src.k;
                tile.src_v[row] = src.v;
            }
        }
        __syncwarp();
        // Use L1 for PCIe misses; stream GPU-resident data through L2 to preserve L1 for metadata and logits.
        const bool mapped_miss = p.host_mapped && misses &&
                                 first < real_slots && first + kRows > static_slots + hits * kPage;
        if (!mapped_miss) {
            load_rows<true>(tile, lane);
        } else {
            load_rows<false>(tile, lane);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        float est_logit[2][2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (r[i].cluster >= 0) {
                const int64_t index = int64_t(group) * p.centroids + r[i].cluster;
                r[i].mass = as_float(__ldg(static_cast<const T*>(p.cluster_sizes) + index));
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int head = first_head + 2 * t + j;
                    if (head < p.heads) {
                        est_logit[i][j] = __ldg(&p.logits[(int64_t(group) * p.heads + head) * p.centroids + r[i].cluster]);
                    }
                }
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        // In direct mode hits precede misses; consume old slots before admitting to the same cache.
        if (Direct && updates) __syncthreads();
        float4 raw = {};
        if (first < real_slots) {
            #pragma unroll
            for (int i = 0; i < kHeadDim / 16; ++i) {
                const int r_idx = lane % 16;
                uint4 keys = load_matrix<false>(&tile.k[r_idx][swizzle(r_idx, i * 16 + lane / 16 * 8)]);
                mma<T>(raw, keys, q[i]);
            }
        }
        float4 est_dot = {};
        if (rows > real_slots && first + kRows > real_slots && first < rows) {
            const T* qsq_row = quad < head_count ? &q_sq_smem[quad][2 * t] : nullptr;
            #pragma unroll
            for (int i = 0; i < kHeadDim / 16; ++i) {
                const int r_idx = lane % 16;
                uint4 sig = load_matrix<false>(&tile.k[r_idx][swizzle(r_idx, i * 16 + lane / 16 * 8)]);
                uint2 qsq = qsq_row
                    ? make_uint2(*reinterpret_cast<const unsigned*>(qsq_row + i * 16),
                                 *reinterpret_cast<const unsigned*>(qsq_row + i * 16 + 8))
                    : make_uint2(0, 0);
                mma<T>(est_dot, sig, qsq);
            }
        }
        float score[2][2] = {{raw.x * p.scale, raw.y * p.scale}, {raw.z * p.scale, raw.w * p.scale}};
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = quad + 8 * i;
            if (r[i].cluster >= 0) {
                if (r[i].mass <= 0.f) {
                    r[i].k = nullptr;
                    #pragma unroll
                    for (int d = t * 8; d < kHeadDim; d += 32) {
                        *reinterpret_cast<uint4*>(&tile.v[row][swizzle(row, d)]) = make_uint4(0, 0, 0, 0);
                    }
                } else {
                    const float dots[2] = {
                        i == 0 ? est_dot.x : est_dot.z,
                        i == 0 ? est_dot.y : est_dot.w,
                    };
                    // Fold the per-head correction into the logit before softmax: f itself need not fit in FP16.
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int local_h = 2 * t + j;
                        const int head = first_head + local_h;
                        if (head < p.heads) {
                            float dot = dots[j];
                            if constexpr (std::is_same_v<T, __half>) dot *= q_sq_scale[local_h];
                            score[i][j] = est_logit[i][j] + __logf(1.f + fmaxf(0.f, dot));
                        } else {
                            score[i][j] = 0.f;
                        }
                    }
                }
            }
            if (!r[i].k) score[i][0] = score[i][1] = -INFINITY;
            if (!first_head && r[i].admission >= 0) {
                const int token = r[i].admission;
                int page = token / kPage;
                if (cache_write) page = p.update_ids[int64_t(group) * p.capacity + page];
                const int64_t dest = (write_base + page) * kPage + token % kPage;
                #pragma unroll
                for (int d = t * 8; d < kHeadDim; d += 32) {
                    const int sd = swizzle(row, d);
                    *reinterpret_cast<uint4*>(write_k + dest * kHeadDim + d) = *reinterpret_cast<const uint4*>(&tile.k[row][sd]);
                    *reinterpret_cast<uint4*>(write_v + dest * kHeadDim + d) = *reinterpret_cast<const uint4*>(&tile.v[row][sd]);
                }
            }
        }
        float rescale[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float m = fmaxf(score[0][j], score[1][j]);
            #pragma unroll
            for (int step = 4; step <= 16; step *= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, step));
            m = fmaxf(m, maximum[j]);
            rescale[j] = maximum[j] == -INFINITY ? 0.f : __expf(maximum[j] - m);
            float sum = 0.f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                float prob = r[i].k ? __expf(score[i][j] - m) : 0.f;
                sum = fmaf(prob, r[i].mass, sum);
                // The scaled low part also carries probabilities below the FP16 subnormal range.
                T hi = as_scalar<T>(prob);
                tile.prob[0][quad + i * 8][2 * t + j] = hi;
                tile.prob[1][quad + i * 8][2 * t + j] = as_scalar<T>((prob - as_float(hi)) * residual_scale);
            }
            #pragma unroll
            for (int step = 4; step <= 16; step *= 2) sum += __shfl_xor_sync(0xffffffff, sum, step);
            denom[j] = fmaf(denom[j], rescale[j], sum);
            maximum[j] = m;
        }
        __syncwarp();
        uint2 prob[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            unsigned addr = __cvta_generic_to_shared(&tile.prob[j][lane % 16][0]);
            asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                : "=r"(prob[j].x), "=r"(prob[j].y) : "r"(addr) : "memory");
        }
        #pragma unroll
        for (int i = 0; i < kHeadDim / 16; ++i) {
            const int v_row = lane % 8 + lane / 16 * 8;
            uint4 v = load_matrix<true>(&tile.v[v_row][swizzle(v_row, i * 16 + (lane / 8 % 2) * 8)]);
            float4 delta = {};
            mma<T>(delta, v, prob[1]);
            delta.x /= residual_scale; delta.y /= residual_scale;
            delta.z /= residual_scale; delta.w /= residual_scale;
            mma<T>(delta, v, prob[0]);
            output[i].x = fmaf(output[i].x, rescale[0], delta.x);
            output[i].y = fmaf(output[i].y, rescale[1], delta.y);
            output[i].z = fmaf(output[i].z, rescale[0], delta.z);
            output[i].w = fmaf(output[i].w, rescale[1], delta.w);
        }
        __syncwarp();
    }
    __syncthreads();
    WarpPartial& partial = smem.partial[warp];
    if (quad == 0) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            partial.maximum[2 * t + j] = maximum[j];
            partial.denom[2 * t + j] = denom[j];
        }
    }
    #pragma unroll
    for (int i = 0; i < kHeadDim / 16; ++i) {
        int d = 16 * i + quad;
        partial.value[2 * t][d] = output[i].x;
        partial.value[2 * t + 1][d] = output[i].y;
        partial.value[2 * t][d + 8] = output[i].z;
        partial.value[2 * t + 1][d + 8] = output[i].w;
    }
    __syncthreads();
    for (int h = warp; h < head_count; h += kWarps) {
        float m = -INFINITY, total = 0.f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) m = fmaxf(m, smem.partial[w].maximum[h]);
        float o[4] = {};
        if (m > -INFINITY) {
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const WarpPartial& src = smem.partial[w];
                float factor = src.denom[h] > 0.f ? __expf(src.maximum[h] - m) : 0.f;
                total = fmaf(factor, src.denom[h], total);
                #pragma unroll
                for (int d = 0; d < 4; ++d) o[d] = fmaf(factor, src.value[h][4 * lane + d], o[d]);
            }
        }
        const int head = first_head + h;
        const int64_t gh = int64_t(group) * p.heads + head;
        const int64_t base = partial_offset(p, group, part, head);
        float inv = total > 0.f ? 1.f / total : 0.f;
        if constexpr (Direct) {
            #pragma unroll
            for (int d = 0; d < 4; ++d) static_cast<T*>(p.out)[gh * kHeadDim + 4 * lane + d] = as_scalar<T>(o[d] * inv);
        } else if (total > 0.f) {
            *reinterpret_cast<float4*>(p.partials + base + 4 * lane) =
                make_float4(o[0] * inv, o[1] * inv, o[2] * inv, o[3] * inv);
        }
        if (!lane) {
            if constexpr (!Direct) p.partials[base + kHeadDim] = total > 0.f ? m + __logf(total) : -INFINITY;
        }
    }
}

template <typename T>
__global__ __launch_bounds__(kWarps * 32) void merge_and_admit(DecodeParams p) {
    __shared__ float weights[kMaxSplits];
    __shared__ float4 warp_out[kWarps][32];
    __shared__ float shared_sum;
    const int blocks_per_group = p.heads + p.copy_blocks;
    const int group = blockIdx.x / blocks_per_group;
    const int role = blockIdx.x % blocks_per_group;
    if (role < p.heads) {
        const int head = role;
        const int lane = threadIdx.x % 32;
        const int warp = threadIdx.x / 32;
        if (warp == 0) {
            float maximum = -INFINITY;
            for (int part = lane; part < p.parts; part += 32) {
                maximum = fmaxf(maximum, p.partials[partial_offset(p, group, part, head) + kHeadDim]);
            }
            #pragma unroll
            for (int offset = 16; offset; offset >>= 1) {
                maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
            }
            float sum = 0.0f;
            for (int part = lane; part < p.parts; part += 32) {
                const float lse = p.partials[partial_offset(p, group, part, head) + kHeadDim];
                const float weight = lse == -INFINITY ? 0.0f : __expf(lse - maximum);
                weights[part] = weight;
                sum += weight;
            }
            #pragma unroll
            for (int offset = 16; offset; offset >>= 1) {
                sum += __shfl_xor_sync(0xffffffff, sum, offset);
            }
            if (lane == 0) {
                shared_sum = sum;
            }
        }
        __syncthreads();
        // All warps reduce disjoint partitions in parallel, skipping empty splits.
        float4 values = {};
        for (int part = warp; part < p.parts; part += kWarps) {
            const float weight = weights[part];
            if (weight > 0.0f) {
                const float4 v = *reinterpret_cast<const float4*>(p.partials + partial_offset(p, group, part, head) + lane * 4);
                values.x = fmaf(weight, v.x, values.x);
                values.y = fmaf(weight, v.y, values.y);
                values.z = fmaf(weight, v.z, values.z);
                values.w = fmaf(weight, v.w, values.w);
            }
        }
        warp_out[warp][lane] = values;
        __syncthreads();
        if (warp == 0) {
            #pragma unroll
            for (int w = 1; w < kWarps; ++w) {
                const float4 v = warp_out[w][lane];
                values.x += v.x; values.y += v.y; values.z += v.z; values.w += v.w;
            }
            const float* merged = reinterpret_cast<const float*>(&values);
            const float sum = shared_sum;
            const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int64_t index = (int64_t(group) * p.heads + head) * kHeadDim + lane * 4 + d;
                static_cast<T*>(p.out)[index] = as_scalar<T>(merged[d] * inv);
            }
        }
    } else {
        // All hit-page reads finished in decode_partials, so evicted slots are now safe to overwrite.
        const int count = p.update_counts[group];
        if (!count || !p.hit_counts[group]) return;
        const int split = role - p.heads;
        const int64_t vectors = int64_t(count) * kPage * kHeadDim / 8;
        for (int64_t vector = split * kWarps * 32 + threadIdx.x;
             vector < vectors; vector += int64_t(p.copy_blocks) * kWarps * 32) {
            const int page = vector / (kPage * kHeadDim / 8);
            const int row = vector / (kHeadDim / 8) % kPage;
            const int column = vector % (kHeadDim / 8) * 8;
            if (row < p.miss_sizes[int64_t(group) * p.capacity + page]) {
                const int destination = p.update_ids[int64_t(group) * p.capacity + page];
                const int64_t source = ((int64_t(group) * p.admission_pages + page) * kPage + row) * kHeadDim + column;
                const int64_t target = ((int64_t(group) * p.cache_pages + destination) * kPage + row) * kHeadDim + column;
                *reinterpret_cast<uint4*>(static_cast<T*>(p.cache_k) + target) =
                    *reinterpret_cast<const uint4*>(static_cast<const T*>(p.admission_k) + source);
                *reinterpret_cast<uint4*>(static_cast<T*>(p.cache_v) + target) =
                    *reinterpret_cast<const uint4*>(static_cast<const T*>(p.admission_v) + source);
            }
        }
    }
}

int decode_splits(int groups, int heads, int indexed_rows, int device_index) {
    const int sms = at::cuda::getDeviceProperties(device_index)->multiProcessorCount;
    const int64_t parallel_groups = int64_t(groups) * ((heads + kHeads - 1) / kHeads);
    const int occupancy_splits = (2 * sms + parallel_groups - 1) / parallel_groups;
    const int blocks = (int64_t(indexed_rows) + kBlockRows - 1) / kBlockRows;
    // Four indexed tiles amortize a partial result. On short, already occupied grids a merge costs more.
    constexpr int TilesPerSplit = 4;
    if (occupancy_splits == 1 && blocks <= 32) return 1;
    const int work_splits = (int64_t(indexed_rows) + TilesPerSplit * kBlockRows - 1) / (TilesPerSplit * kBlockRows);
    return std::max(1, std::min({kMaxSplits, blocks, std::max(occupancy_splits, work_splits)}));
}

torch::Tensor decode_workspace(const torch::Tensor& reference, int groups, int heads, int dim, int indexed_rows) {
    const c10::cuda::CUDAGuard guard(reference.device());
    const int parts = decode_splits(groups, heads, indexed_rows, reference.get_device());
    return torch::empty({groups, parts, heads, dim + 4}, reference.options().dtype(at::kFloat));
}

void dispatch(DecodeParams& p, const torch::Tensor& q, const torch::Tensor& workspace, const torch::Tensor& out) {
    p.q = q.data_ptr();
    p.parts = workspace.size(1);
    p.partials = workspace.data_ptr<float>();
    p.out = out.data_ptr();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device());
    auto launch = [&](auto scalar) {
        using T = decltype(scalar);
        const int head_tiles = (p.heads + kHeads - 1) / kHeads;
        if (p.parts == 1 && head_tiles == 1) {
            decode_partials<T, true><<<p.groups, kWarps * 32, 0, stream>>>(p);
        } else {
            decode_partials<T, false><<<p.groups * p.parts * head_tiles, kWarps * 32, 0, stream>>>(p);
            merge_and_admit<T><<<p.groups * (p.heads + p.copy_blocks), kWarps * 32, 0, stream>>>(p);
        }
    };
    if (q.scalar_type() == at::kHalf) {
        launch(__half{});
    } else {
        launch(__nv_bfloat16{});
    }
}

void fused_sparse_attention(
    const torch::Tensor& q, const torch::Tensor& steady_k, const torch::Tensor& steady_v,
    const torch::Tensor& host_k, const torch::Tensor& host_v,
    const torch::Tensor& cache_k, const torch::Tensor& cache_v,
    const torch::Tensor& logits, const torch::Tensor& centroid_v,
    const torch::Tensor& cluster_sizes, const torch::Tensor& sigma,
    const torch::Tensor& cluster_ids, int nprobe,
    const torch::Tensor& hit_ids, const torch::Tensor& hit_sizes, const torch::Tensor& hit_counts,
    const torch::Tensor& miss_ids, const torch::Tensor& miss_sizes, const torch::Tensor& miss_counts,
    const torch::Tensor& update_ids, const torch::Tensor& update_counts,
    const torch::Tensor& static_length, const torch::Tensor& admission_k, const torch::Tensor& admission_v,
    const torch::Tensor& workspace, const torch::Tensor& out) {
    const c10::cuda::CUDAGuard guard(q.device());
    const int dim = q.size(3);
    DecodeParams p{};
    p.groups = q.size(0);
    p.heads = q.size(2);
    const int64_t row_width = int64_t(p.groups) * dim;
    p.steady_stride = steady_k.numel() / row_width;
    p.host_stride = host_k.numel() / row_width;
    p.capacity = miss_ids.size(1);
    p.cache_pages = cache_k.numel() / (row_width * kPage);
    p.admission_pages = admission_k.numel() / (row_width * kPage);
    p.centroids = cluster_sizes.size(1);
    p.selected = cluster_ids.size(1);
    p.nprobe = nprobe;
    if (p.selected > p.nprobe) {
        p.logits = logits.data_ptr<float>();
    }
    p.steady_k = steady_k.data_ptr(); p.steady_v = steady_v.data_ptr();
    p.host_k = host_k.data_ptr(); p.host_v = host_v.data_ptr();
    p.host_mapped = !host_k.is_cuda();
    p.cache_k = cache_k.data_ptr(); p.cache_v = cache_v.data_ptr();
    p.centroid_v = centroid_v.data_ptr(); p.cluster_sizes = cluster_sizes.data_ptr();
    p.sigma = sigma.data_ptr(); p.cluster_ids = cluster_ids.data_ptr<int64_t>();
    p.cluster_id_stride = cluster_ids.stride(0);
    p.hit_ids = hit_ids.data_ptr<int>(); p.hit_sizes = hit_sizes.data_ptr<int>(); p.hit_counts = hit_counts.data_ptr<int>();
    p.miss_ids = miss_ids.data_ptr<int>(); p.miss_sizes = miss_sizes.data_ptr<int>(); p.miss_counts = miss_counts.data_ptr<int>();
    p.update_ids = update_ids.data_ptr<int>(); p.update_counts = update_counts.data_ptr<int>();
    p.lengths = static_length.data_ptr<int>();
    p.admission_k = admission_k.data_ptr(); p.admission_v = admission_v.data_ptr();
    p.scale = static_cast<float>(1.0 / std::sqrt(double(dim)));
    const int sms = at::cuda::getDeviceProperties(q.get_device())->multiProcessorCount;
    p.copy_blocks = std::min<int64_t>((int64_t(p.admission_pages) * dim + 255) / 256,
                                     std::max(1, (sms + p.groups - 1) / p.groups));
    dispatch(p, q, workspace, out);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    m.def("attention_num_splits", [](int groups, int heads, int max_rows, int device_index) {
        return decode_splits(groups, heads, max_rows, device_index);
    });
    m.def("attention_workspace", [](const torch::Tensor& q, int groups, int heads, int dim, int max_rows) {
        return decode_workspace(q, groups, heads, dim, max_rows);
    });
    m.def("fused_sparse_attention", &fused_sparse_attention, "Fused sparse decode for head_dim=128.");
}
