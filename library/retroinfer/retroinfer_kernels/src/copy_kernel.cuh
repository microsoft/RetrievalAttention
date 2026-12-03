#ifndef COPY_CUH
#define COPY_CUH

// vector dimension
#define DIM 128

// chunk_size = 8, dim = 128, float16 ==> 8*128*2=2048 Bytes
// PTYPE = int2 (8 Bytes) ==> BLOCK_SIZE_CP = 256 (one chunk has 256 int2 data)
#define CHUNK_DATA_SIZE (CHUNK_SIZE * DIM * DATA_BYTES)
#define BLOCK_SIZE_CP (CHUNK_DATA_SIZE / sizeof(PTYPE))

// one vector has (128*2/8)=32 int2 data
#define VECTOR_SIZE_CP ((DIM * DATA_BYTES) / sizeof(PTYPE))

// At most 512 source indices per tile: one tile copies up to 512 KV vectors of one cluster.
#define INDEX_BUFFER_SIZE_CP 512


// copy the vector from src based on src_index to dst
template <typename T>
__device__ __forceinline__ void random_vector_copy_kernel(
    T *src,
    T *dst,
    int* src_index,         // src vector-level index
    int src_size_per_group, // data number per group for src
    int dst_size_per_group, // data number per group for dst
    int cpy_vector_num,     // copy vector number
    int dst_start,          // dst start index (vector-level)
    int bid)                // group id
{
    int64_t bid_64 = bid; // need to cast to int64_t to make sure index not overflow.
    int64_t src_base = (bid_64 * src_size_per_group) * DATA_BYTES / sizeof(T);
    int64_t dst_base = (bid_64 * dst_size_per_group) * DATA_BYTES / sizeof(T);
    dst_base += dst_start * VECTOR_SIZE_CP;
    int copy_size = cpy_vector_num * VECTOR_SIZE_CP;   // copy size in sizeof(T) Bytes

#pragma unroll
    for (int idx = threadIdx.x; idx < copy_size; idx += BLOCK_SIZE_CP) {
        int src_idx = src_index[idx / VECTOR_SIZE_CP];
        dst[dst_base + idx] = src[src_base + src_idx * VECTOR_SIZE_CP + idx % VECTOR_SIZE_CP];
    }
}


// rearrange keys & values into clusters
template <typename T>
__global__ void gather_copy_append(
    T *src_keys, T *dst_keys,           // src and dst for keys
    T *src_values, T *dst_values,       // src and dst for values

    int src_size_per_group,     // data number per group for src
    int dst_size_per_group,     // data number per group for dst

    int *src_indices,           // src vector-level index, shape (group_num, cluster_num, max_cluster_size)
    int *dst_cumsum,            // dst cluster size cumsum, shape (group_num, n_centroids)
    int copy_cluster_num,       // src_indices.shape[1]
    int max_cluster_size,       // src_indices.shape[2]
    int n_centroids,            // dst_cumsum.shape[1]
    int dst_start_cluster       // start cluster id to append
) {
    extern __shared__ int src_idx[];
    if (copy_cluster_num == 0 || max_cluster_size == 0) return;

    // Grid order: [group][cluster][tile]; each block copies one tile vectors of one cluster.
    int tiles_per_cluster = (max_cluster_size + INDEX_BUFFER_SIZE_CP - 1) / INDEX_BUFFER_SIZE_CP;
    int bid = blockIdx.x / (copy_cluster_num * tiles_per_cluster);              // group ID
    int copy_idx = blockIdx.x / tiles_per_cluster % copy_cluster_num;           // source cluster ID in this group
    int vector_start = blockIdx.x % tiles_per_cluster * INDEX_BUFFER_SIZE_CP;   // first vector index of the tile

    int* dst_cumsum_group = dst_cumsum + static_cast<int64_t>(bid) * n_centroids;

    int dst_cluster = dst_start_cluster + copy_idx; // start cluster idx for this tile
    int first_vector = dst_cluster == 0 ? 0 : dst_cumsum_group[dst_cluster - 1]; // first vector index of the cluster
    int dst_start = first_vector + vector_start; // start copy vector index of this tile

    int copy_count = min(INDEX_BUFFER_SIZE_CP, dst_cumsum_group[dst_cluster] - first_vector - vector_start);
    if (copy_count <= 0) return;

    int* src_indices_cpy = src_indices + (static_cast<int64_t>(bid) * copy_cluster_num + copy_idx) * max_cluster_size;
    // Only this tile's valid indices are read
    for (int col = threadIdx.x; col < copy_count; col += BLOCK_SIZE_CP) {
        src_idx[col] = src_indices_cpy[vector_start + col];
    }
    __syncthreads();

    // copy KV of this tile, one block copy one chunk of vectors once.
    random_vector_copy_kernel(src_keys, dst_keys, src_idx, src_size_per_group, dst_size_per_group, copy_count, dst_start, bid);
    random_vector_copy_kernel(src_values, dst_values, src_idx, src_size_per_group, dst_size_per_group, copy_count, dst_start, bid);
}


// convert selected top-nprobe clusters to vector offsets and valid sizes of CHUNK_SIZE pages
__global__ void select_cluster_pages_kernel(
    const int64_t* indices, int64_t indices_stride,  // selected cluster IDs and group stride
    const int* offsets, int64_t offsets_stride,      // cluster size prefix sums and group stride
    int nprobe, int capacity,
    int* page_ids, int* page_sizes, int* page_counts
) {
    __shared__ int considered, pages;
    const int group = blockIdx.x;
    if (threadIdx.x == 0) {
        considered = 0;  // current number of claimed pages
        pages = 0;       // current number of actually copied pages
    }
    __syncthreads();
    // One block per group.
    for (int index = threadIdx.x; index < nprobe; index += blockDim.x) {
        const int64_t cluster = indices[int64_t(group) * indices_stride + index]; // cluster id
        const int64_t base = int64_t(group) * offsets_stride + cluster;
        const int start = offsets[base];
        const int length = offsets[base + 1] - start;
        const int count = (length + CHUNK_SIZE - 1) / CHUNK_SIZE;  // convert to number of CHUNK_SIZE pages
        if (count == 0) continue;
        // claim pages for this cluster, considered always grows but pages only counts successfully claimed ones
        if (atomicAdd(&considered, count) + count > capacity) break;
        const int first = atomicAdd(&pages, count);
        for (int page = 0; page < count; ++page) {
            const int64_t position = int64_t(group) * capacity + first + page;
            page_ids[position] = start + page * CHUNK_SIZE; // vector-level indices
            page_sizes[position] = min(CHUNK_SIZE, length - page * CHUNK_SIZE);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) page_counts[group] = pages;
}

#endif // COPY_CUH
