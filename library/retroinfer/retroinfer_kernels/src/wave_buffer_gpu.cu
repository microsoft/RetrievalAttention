#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include <cuda_runtime.h>

#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>

#include <iostream>
#include <unordered_map>
#include <unordered_set>
#include <list>
#include <vector>
#include <tuple>
#include <stdexcept>
#include <cstdint>
#include <cctype>
#include <fstream>
#include <string>
#include <optional>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include "thread_pool.hpp"

class ThreadPool {
private:
    MyThreadPool* threadpool;

public:
    ThreadPool(int num_threads) {
        threadpool = new MyThreadPool();
        threadpool->Start(static_cast<uint32_t>(num_threads));
    }

    ~ThreadPool() {
        threadpool->Stop();
        delete threadpool;
    }

    MyThreadPool* get() {
        return threadpool;
    }
};

static constexpr size_t kHugePageSize = 2ULL * 1024 * 1024;

// Query the PCIe-local NUMA node of a CUDA device from Linux sysfs, or -1 if unavailable.
static int get_device_numa_node(int device_id) {
    char bus_id[32];
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device_id) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    std::string bdf(bus_id);
    for (char& c : bdf) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    std::ifstream ifs("/sys/bus/pci/devices/" + bdf + "/numa_node");
    if (!ifs && bdf.size() > 12 && bdf.rfind("0000", 0) == 0 && bdf[8] == ':') {
        ifs.open("/sys/bus/pci/devices/" + bdf.substr(4) + "/numa_node");
    }
    int node = -1;
    return (ifs >> node) ? node : -1;
}

// Allocate a pinned CPU tensor backed by mmap + 2 MiB transparent hugepages (THP)
torch::Tensor empty_pinned(std::vector<int64_t> sizes, torch::ScalarType dtype, bool portable = true) {
    auto options = torch::TensorOptions().dtype(dtype).device(torch::kCPU);

    int64_t numel = 1;
    for (int64_t s : sizes) {
        TORCH_CHECK(s >= 0, "empty_pinned: negative dimension size ", s);
        numel *= s;
    }
    if (numel == 0) {
        return torch::empty(sizes, options);
    }

    // Initialize PyTorch's CUDA context so Tensor::is_pinned() and non_blocking copies recognize this buffer.
    at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);

    // Use 2 MiB alignment + THP for large buffers, and standard OS page alignment for small ones.
    const size_t nbytes = static_cast<size_t>(numel) * c10::elementSize(dtype);
    const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const bool use_hugepage = nbytes >= kHugePageSize;
    const size_t align = use_hugepage ? kHugePageSize : page_size;
    const size_t aligned_bytes = (nbytes + align - 1) & ~(align - 1);

    void* ptr = nullptr;
    if (use_hugepage) {
        // Over-reserve by 2 MiB so we can align the base address to a 2 MiB boundary, then trim slack.
        const size_t reserve_bytes = aligned_bytes + kHugePageSize;
        void* raw = mmap(nullptr, reserve_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        TORCH_CHECK(raw != MAP_FAILED, "empty_pinned: mmap failed for ", aligned_bytes, " bytes");

        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t aligned_addr = (raw_addr + kHugePageSize - 1) & ~(kHugePageSize - 1);
        const size_t prefix = aligned_addr - raw_addr;
        const size_t suffix = reserve_bytes - prefix - aligned_bytes;
        if (prefix > 0) munmap(raw, prefix);
        if (suffix > 0) munmap(reinterpret_cast<void*>(aligned_addr + aligned_bytes), suffix);

        ptr = reinterpret_cast<void*>(aligned_addr);
        // Best-effort THP hint; silently falls back to 4 KiB pages if THP is disabled.
        (void)madvise(ptr, aligned_bytes, MADV_HUGEPAGE);
    } else {
        ptr = mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        TORCH_CHECK(ptr != MAP_FAILED, "empty_pinned: mmap failed for ", aligned_bytes, " bytes");
    }

    // Mapped: UVA zero-copy reads from GPU kernels; Portable: accessible from all GPUs when shared across devices.
    const unsigned int flags = cudaHostRegisterMapped | (portable ? cudaHostRegisterPortable : 0u);
    int reg_device = 0;
    cudaGetDevice(&reg_device);

#ifdef SYS_mbind
    if (!portable) {
        const int numa_node = get_device_numa_node(reg_device);
        constexpr int kMpolPreferred = 1;
        constexpr size_t kMaskWords = 16;
        constexpr unsigned long kMaxNode = kMaskWords * sizeof(unsigned long) * 8;
        if (numa_node >= 0 && static_cast<unsigned long>(numa_node) < kMaxNode - 1) {
            unsigned long nodemask[kMaskWords] = {};
            nodemask[numa_node / (sizeof(unsigned long) * 8)] =
                1UL << (numa_node % (sizeof(unsigned long) * 8));
            // Prefer GPU-local NUMA node; spills page-by-page to neighboring nodes if full.
            (void)syscall(SYS_mbind, ptr, aligned_bytes, kMpolPreferred, nodemask, kMaxNode, 0UL);
        }
    }
#endif

    cudaError_t err = cudaHostRegister(ptr, aligned_bytes, flags);
    if (err != cudaSuccess) {
        munmap(ptr, aligned_bytes);
        TORCH_CHECK(false, "empty_pinned: cudaHostRegister failed (", aligned_bytes,
                    " bytes, device=", reg_device, ", portable=", portable,
                    "): ", cudaGetErrorString(err));
    }

    // Automatically unpin on the originating device and return pages to the OS when the tensor is destroyed.
    auto deleter = [aligned_bytes, reg_device](void* p) {
        if (!p) return;
        int prev_device = -1;
        bool switched = (cudaGetDevice(&prev_device) == cudaSuccess && prev_device != reg_device);
        if (switched && cudaSetDevice(reg_device) != cudaSuccess) {
            cudaGetLastError();
            switched = false;
        }
        cudaError_t e = cudaHostUnregister(p);
        // Clear sticky error if called during process teardown after CUDA driver shutdown.
        if (e != cudaSuccess) cudaGetLastError();
        if (switched) {
            if (cudaSetDevice(prev_device) != cudaSuccess) cudaGetLastError();
        }
        munmap(p, aligned_bytes);
    };

    return torch::from_blob(ptr, sizes, deleter, options);
}


struct ClusterDescriptorGPU {
    bool inBlockCache = false;      // whether the cluster is in the block cache
    int* GPUBlockIDs = nullptr;     // GPU block ids of the cluster, can be incontiguous
    int CPUStartIndex = 0;          // start CPU vector index of the cluster
    int BlockNum = 0;               // number of blocks of the cluster
    int LastBlockSize = 0;          // valid vector number of the last block (only last block may be not full)
    bool CLOCK_bit = false;         // for CLOCK cache replacement policy
    int lock = 0;                   // multi-thread lock
};


__device__ inline unsigned long long int packData(int a, int b, int c) {
    unsigned long long int ua = (unsigned int)a;
    unsigned long long int ub = (unsigned int)b;
    unsigned long long int uc = (unsigned int)c;
    return (uc << 32) | (ub << 16) | ua;
}

__device__ inline void unpackData(uint64_t x, int &a, int &b, int &c) {
    a = (int)(x & 0xFFFF);          // 低16位
    b = (int)((x >> 16) & 0xFFFF);  // 中16位
    c = (int)(x >> 32);             // 高32位
}

// atomicAdd 更新 packed 64-bit 值
__device__ inline uint64_t atomicAddPacked(uint64_t *addr, int da, int db, int dc) {
    unsigned long long int delta = packData(da, db, dc);
    unsigned long long int old_value = atomicAdd((unsigned long long int*)addr, delta);
    return (uint64_t)old_value;
}


class BufferManagerGPU {
private:
    int capacity;                   // number of total blocks for Cache
    int block_size;                 // vector number per block
    int max_consider_block;         // max consider block number for one access

    // CLOCK cache parameters
    int* cache_block_status = nullptr;  // status of cache blocks
    int free_block_num = 0;         // free block number in the cache
    int CLOCK_pointer = 0;          // pointer for CLOCK replacement policy
public:
    __device__ void init(
        int _capacity, int _block_size, int _max_consider_block, int* _cache_block_status
    ) {
        capacity = _capacity;
        block_size = _block_size;
        max_consider_block = _max_consider_block;

        cache_block_status = _cache_block_status;
        free_block_num = _capacity;
        CLOCK_pointer = 0;
    }

    __device__ void batch_access(
        ClusterDescriptorGPU* cluster_descriptors, const int64_t* keys, 
        int* hit_block_ids, int* hit_block_sizes, int* hit_block_sizes_cumsum, int* hit_block_nums,
        int* miss_block_ids, int* miss_block_sizes, int* miss_block_sizes_cumsum, int* miss_block_nums,
        int* update_block_ids, int* update_block_sizes, int* update_block_sizes_cumsum, int* update_block_nums,
        const int max_cluster_num, const int num
    ) {
        extern __shared__ int64_t s[];  // shared memory
        int64_t* _miss_keys = s;                                    // store miss keys
        uint64_t* miss_indices_ptr = (uint64_t*)(_miss_keys + num); // miss_idx || miss_block_idx || miss_cumsum
        int64_t* _hit_keys = _miss_keys + num + 1;                  // store hit keys
        uint64_t* hit_indices_ptr = (uint64_t*)(_hit_keys + num);   // hit_idx || hit_block_idx || hit_cumsum
        int* _miss_start_block_ids = (int*)(_hit_keys + num + 1);   // store start block ids for missing keys
        int* miss_num_ptr = _miss_start_block_ids + num;            // number of missing keys
        int* hit_num_ptr = miss_num_ptr + 1;                        // number of hit keys
        int* admiss_num_ptr = hit_num_ptr + 1;                      // number of admissible keys
        int* total_blocks_needed_ptr = admiss_num_ptr + 1;          // total #blocks needed for admissible keys
        int* consider_block_num_ptr = total_blocks_needed_ptr + 1;  // #blocks considered for this access
        int* free_block_idx_ptr = consider_block_num_ptr + 1;       // count of selected cache blocks of admissible keys
        int* s_clock_ptr = free_block_idx_ptr + 1;                  // shared-memory cache of CLOCK_pointer during eviction
        int* s_free_block_num = s_clock_ptr + 1;                    // shared-memory cache of free_block_num during eviction
        
        if (num == 0) {
            hit_block_nums[0] = 0;
            miss_block_nums[0] = 0;
            update_block_nums[0] = 0;
            return;
        }

        // clear previous results
        if (threadIdx.x == 0) {
            *miss_indices_ptr = 0;
            *hit_indices_ptr = 0;
            *miss_num_ptr = 0;
            *hit_num_ptr = 0;
            *admiss_num_ptr = 0;
            *total_blocks_needed_ptr = 0;
            *consider_block_num_ptr = 0;
            *free_block_idx_ptr = 0;
            *s_clock_ptr = CLOCK_pointer;
            *s_free_block_num = free_block_num;
        }
        __syncthreads();

        // process each key (cluster)
        // Limitations:
        // `num` should less than 65536 (max value of uint16)
        // `max_consider_block` should less than 65536 (max value of uint16)
        for (int i = threadIdx.x; i < num; i += blockDim.x) {
            const int64_t& key = keys[i];
            auto& cluster_descriptor = cluster_descriptors[key];
            int clusterBlockNum = cluster_descriptor.BlockNum;

            // skip empty clusters (BlockNum == 0)
            if (clusterBlockNum == 0) continue;
            
            int consider_block_num = atomicAdd(consider_block_num_ptr, clusterBlockNum);
            // ignore clusters that can not fit in the buffer (exceed max_consider_block)
            if (consider_block_num + clusterBlockNum > max_consider_block) {
                // printf("Warning: retrieved pages exceeds max consider pages, will skip the remaining clusters, please increase buffer_cluster_num to solve this.\n");
                break;
            }
            
            // miss keys, copy from CPU
            if (!cluster_descriptor.inBlockCache) {
                // atomic operation to get the write position
                uint64_t old_indices = atomicAddPacked(miss_indices_ptr, 1, clusterBlockNum, 
                                                       block_size*(clusterBlockNum-1)+cluster_descriptor.LastBlockSize);
                int miss_idx, miss_block_idx, current_miss_cumsum;
                unpackData(old_indices, miss_idx, miss_block_idx, current_miss_cumsum);

                // judge if admissible
                if (miss_block_idx + clusterBlockNum <= std::min(max_consider_block, capacity)) {
                    atomicMax(admiss_num_ptr, miss_idx + 1);
                    atomicMax(total_blocks_needed_ptr, miss_block_idx + clusterBlockNum);
                }

                _miss_keys[miss_idx] = key;
                _miss_start_block_ids[miss_idx] = miss_block_idx;

                int CPUStartID = cluster_descriptor.CPUStartIndex;
                for (int j = 0; j < clusterBlockNum - 1; ++j) {
                    miss_block_ids[miss_block_idx] = CPUStartID;
                    miss_block_sizes[miss_block_idx] = block_size;
                    if (miss_block_sizes_cumsum) miss_block_sizes_cumsum[miss_block_idx] = current_miss_cumsum;
                    current_miss_cumsum += block_size;
                    CPUStartID += block_size;
                    miss_block_idx++;
                }
                // last block
                miss_block_ids[miss_block_idx] = CPUStartID;
                miss_block_sizes[miss_block_idx] = cluster_descriptor.LastBlockSize;
                if (miss_block_sizes_cumsum) miss_block_sizes_cumsum[miss_block_idx] = current_miss_cumsum;
            
            // hit keys, copy from GPU Cache
            } else {
                // update CLOCK_bit for hit keys
                cluster_descriptor.CLOCK_bit = true;

                // atomic operation to get the write position
                uint64_t old_indices = atomicAddPacked(hit_indices_ptr, 1, clusterBlockNum, 
                                                       block_size*(clusterBlockNum-1)+cluster_descriptor.LastBlockSize);
                int hit_idx, hit_block_idx, current_hit_cumsum;
                unpackData(old_indices, hit_idx, hit_block_idx, current_hit_cumsum);

                // _hit_keys[hit_idx] = key;

                int* GPUBlockIDs = cluster_descriptor.GPUBlockIDs;
                for (int j = 0; j < clusterBlockNum - 1; ++j) {
                    hit_block_ids[hit_block_idx] = GPUBlockIDs[j];
                    hit_block_sizes[hit_block_idx] = block_size;
                    if (hit_block_sizes_cumsum) hit_block_sizes_cumsum[hit_block_idx] = current_hit_cumsum;
                    current_hit_cumsum += block_size;
                    hit_block_idx++;
                }
                // last block
                hit_block_ids[hit_block_idx] = GPUBlockIDs[clusterBlockNum - 1];
                hit_block_sizes[hit_block_idx] = cluster_descriptor.LastBlockSize;
                if (hit_block_sizes_cumsum) hit_block_sizes_cumsum[hit_block_idx] = current_hit_cumsum;
            }
        }
        __syncthreads();

        // store the number of hit and miss clusters and blocks
        if (threadIdx.x == 0) {
            int temp1, temp2;
            unpackData(miss_indices_ptr[0], miss_num_ptr[0], miss_block_nums[0], temp1);
            unpackData(hit_indices_ptr[0], hit_num_ptr[0], hit_block_nums[0], temp2);
        }
        
        // no need to update cache (evict & insert)
        if (*admiss_num_ptr == 0) {
            update_block_nums[0] = 0;
            return;
        }

        const int total_needed = *total_blocks_needed_ptr;
        const int lane_id = threadIdx.x & 31;   // lane index within the warp (0-31)

        // evict to ensure we have enough space for the admissible keys
        while (true) {
            // Warp-batched pointer advance in shared memory: lane 0 claims 32 contiguous slots
            int base = -1;
            if (lane_id == 0 && *((volatile int*)s_free_block_num) < total_needed) {
                base = atomicAdd(s_clock_ptr, 32);
            }
            base = __shfl_sync(0xffffffffu, base, 0); // broadcast base from lane 0 to all lanes in the warp
            if (base < 0) { // break if no more space is needed
                break;
            }

            int pos = (base + lane_id) % max_cluster_num;
            ClusterDescriptorGPU* curr_cluster = cluster_descriptors + pos;

            // skip if this cluster is not in cache
            if (curr_cluster->inBlockCache == false) {
                continue;
            }

            if (atomicCAS(&(curr_cluster->lock), 0, 1) == 0) {  // get lock for this cluster
                if (curr_cluster->inBlockCache) {
                    // double-check this cluster is in cache to avoid unnecessary eviction 
                    // due to the time gap between atomicCAS and the first check of inBlockCache
                    if (curr_cluster->CLOCK_bit) {
                        // give a second chance
                        curr_cluster->CLOCK_bit = false;
                    } else {
                        // evict this cluster, 
                        // this code may evict more clusters than expected.
                        // since s_free_block_num may be updated between the two atomicAdd operations.
                        atomicAdd(s_free_block_num, curr_cluster->BlockNum);
                        curr_cluster->inBlockCache = false;
                        curr_cluster->CLOCK_bit = false;
                        for (int i = 0; i < curr_cluster->BlockNum; ++i) {
                            cache_block_status[curr_cluster->GPUBlockIDs[i]] = 0;
                        }
                    }
                }
                // ensure descriptor updates are visible within the block before releasing lock
                __threadfence_block();
                atomicExch(&(curr_cluster->lock), 0);
            }
        }
        __syncthreads();

        // get free block ids, do not need atomicCAS since each thread handles different free blocks
        for (int i = threadIdx.x; i < capacity; i += blockDim.x) {
            // exit early once all needed free blocks have been claimed
            if (*((volatile int*)free_block_idx_ptr) >= total_needed)
                break;
            // find free block
            if (cache_block_status[i] == 0) {
                // atomic operation to get the write position
                int curr_free_block_idx = atomicAdd(free_block_idx_ptr, 1);
                if (curr_free_block_idx >= total_needed)
                    break;  // no need to find more free blocks
                // mark as used
                cache_block_status[i] = 1;
                update_block_ids[curr_free_block_idx] = i;
            }
        }
        if (threadIdx.x == 0) {
            CLOCK_pointer = (*s_clock_ptr) % max_cluster_num;
            free_block_num = (*s_free_block_num) - total_needed;
            update_block_nums[0] = total_needed;
        }
        __syncthreads();

        // insert the admissible keys into the cache
        for (int i = threadIdx.x; i < *admiss_num_ptr; i += blockDim.x) {
            const int64_t& key = _miss_keys[i];
            auto& cluster_descriptor = cluster_descriptors[key];
            cluster_descriptor.inBlockCache = true;
            cluster_descriptor.CLOCK_bit = true;
            int clusterBlockNum = cluster_descriptor.BlockNum;

            int update_block_idx = _miss_start_block_ids[i];
            for (int j = 0; j < clusterBlockNum; ++j) {
                cluster_descriptor.GPUBlockIDs[j] = update_block_ids[update_block_idx];
                if (update_block_sizes) update_block_sizes[update_block_idx] = miss_block_sizes[update_block_idx];
                if (update_block_sizes_cumsum) update_block_sizes_cumsum[update_block_idx] = miss_block_sizes_cumsum[update_block_idx];
                
                // if (j == clusterBlockNum - 1) {
                //     if (miss_block_sizes[update_block_idx] != cluster_descriptor.LastBlockSize) {
                //         printf("ERROR: last miss_block_size (%d) != descriptor_last_block_size (%d)\n", 
                //                miss_block_sizes[update_block_idx], cluster_descriptor.LastBlockSize);
                //     }
                // }

                // move to next block
                update_block_idx++;
            }

            // if (i == *admiss_num_ptr - 1) {
            //     // update_block_nums[0] = *total_blocks_needed_ptr
            //     if (update_block_idx != update_block_nums[0]) {
            //         printf("ERROR: total blocks needed %d, but actual update blocks %d.\n", 
            //                *total_blocks_needed_ptr, update_block_idx);
            //     }
            // }
        }
    }
};


__global__ void init_kernel(
    BufferManagerGPU* caches, int capacity, int block_size, int max_consider_block, int* cache_block_status
) {
    int i = blockIdx.x;
    if (threadIdx.x == 0) {
        caches[i].init(capacity, block_size, max_consider_block, cache_block_status + i * capacity);
    }
}

__global__ void batch_access_kernel(
    BufferManagerGPU* caches, ClusterDescriptorGPU* cluster_descriptors, int64_t* searched_clusters_ptr,
    int* hit_block_ids, int* hit_block_sizes, int* hit_block_sizes_cumsum, int* hit_block_nums,
    int* miss_block_ids, int* miss_block_sizes, int* miss_block_sizes_cumsum, int* miss_block_nums,
    int* update_cache_indices, int* update_block_sizes, int* update_buffer_indices, int* update_block_nums,
    int n_centroids, int active_n_centroids, int64_t searched_stride, int nprobe, int buffer_size
) {
    int i = blockIdx.x;

    // hit keys indices
    auto hit_block_ids_group = hit_block_ids + i * buffer_size;
    auto hit_block_sizes_group = hit_block_sizes + i * buffer_size;
    auto hit_block_sizes_cumsum_group = hit_block_sizes_cumsum ? hit_block_sizes_cumsum + i * buffer_size : nullptr;
    // missing keys indices
    auto miss_block_ids_group = miss_block_ids + i * buffer_size;
    auto miss_block_sizes_group = miss_block_sizes + i * buffer_size;
    auto miss_block_sizes_cumsum_group = miss_block_sizes_cumsum ? miss_block_sizes_cumsum + i * buffer_size : nullptr;
    // update keys indices
    auto update_cache_block_ids_group = update_cache_indices + i * buffer_size;
    auto update_block_sizes_group = update_block_sizes ? update_block_sizes + i * buffer_size : nullptr;
    auto update_buffer_indices_group = update_buffer_indices ? update_buffer_indices + i * buffer_size : nullptr;

    caches[i].batch_access(
        cluster_descriptors + i * n_centroids, searched_clusters_ptr + int64_t(i) * searched_stride,
        hit_block_ids_group, hit_block_sizes_group, hit_block_sizes_cumsum_group, hit_block_nums + i,
        miss_block_ids_group, miss_block_sizes_group, miss_block_sizes_cumsum_group, miss_block_nums + i,
        update_cache_block_ids_group, update_block_sizes_group, update_buffer_indices_group, update_block_nums + i,
        active_n_centroids, nprobe
    );
}


class WaveBufferGPU {
private:
    const int batch_size;       // total batch size
    const int group_num;        // kv_head_num
    int batch_groups;           // batch_size * group_num
    const int dim;              // dimension of the vector

    int nprobe;                 // searched cluster number per group
    const int block_size;       // total vector number for one block
    const int final_n_centroids;  // final number of clusters per group (index may insert new data during decoding)

    const int buffer_size;      // max consider block number for each group
    const int capacity;         // cache capacity

    int device_id;              // CUDA device id for multi-GPU support

    int num_threads;            // used thread number
    int groups_per_thread;      // processed groups per thread for decoding and updating
    int construct_groups_per_thread; // processed groups per thread for construction

    MyThreadPool* pool_;        // thread pool pointer
    
    BufferManagerGPU* caches;   // GPU Buffer manager (CLOCK algorithm)
    int* cache_block_status;    // cache block status, 0 for free, 1 for used

    ClusterDescriptorGPU* cluster_descriptors; // cluster descriptors, (batch_groups, final_n_centroids), CPU pin memory
    ClusterDescriptorGPU* cluster_descriptors_gpu; // cluster descriptors, (batch_groups, final_n_centroids), GPU memory

    // pointer to the retrieved clusters, [batch_groups, stride], but only the first nprobe clusters are valid
    int64_t* searched_clusters_ptr;
    int64_t searched_clusters_stride = 0;

    // input data for re-organizing keys & values based on the clustering results
    // groups = prefill_bsz*group_num when building index during prefilling
    // groups = batch_size*group_num when updating index during decoding
    uint16_t* input_key_ptr;        // (groups, input_seq_length, dim)
    uint16_t* input_value_ptr;      // (groups, input_seq_length, dim)
    int* clusters_ptr;              // token id of each cluster, (groups, n_centroids, max_cluster_size)
    int* cluster_size_ptr;          // cluster size of each cluster, (groups, n_centroids)
    int64_t input_seq_length;
    int64_t max_cluster_size;
    int current_start_batch = 0;    // current processing batch index
    int process_groups = 0;         // clusters.shape[0] and cluster_size.shape[0]
    int n_centroids = 0;            // clusters.shape[1] and cluster_size.shape[1]

    // current sequence length of each group, may update [batch_size*group_num]
    int* last_seq_lengths = nullptr;
    // current number of clusters, may update
    int last_n_centroids;

    // Memory pool for GPUBlockIDs in ClusterDescriptors
    std::vector<int*> block_ids_pools;           // track all pool allocations
    int* block_ids_pool_current = nullptr;       // current pool for construct_func to use
    std::vector<int64_t> per_group_pool_offset;  // per-group start offsets within current pool

    cudaStream_t access_stream;     // CUDA stream for batch access kernel

public:
    // output indices buffer    
    int* hit_block_ids;             // cache block ids of hit keys
    int* hit_block_sizes;           // valid vector number of each hit blocks
    int* hit_block_sizes_cumsum;    // cumsum of hit_block_sizes
    int* hit_block_nums;            // number of hit blocks for each group
    
    int* miss_block_ids;            // cpu offloading block ids of missing keys
    int* miss_block_sizes;          // valid vector number of each missing blocks
    int* miss_block_sizes_cumsum;   // cumsum of miss_block_sizes
    int* miss_block_nums;           // number of missing blocks for each group
        
    int* update_buffer_indices;     // start index of each update blocks in execution buffer (vector-level)
    int* update_block_sizes;        // valid vector number of each update blocks
    int* update_cache_indices;      // cache update block ids
    int* update_block_nums;         // number of update blocks for each group

    // organized KV Cache (in cluster order)
    uint16_t* ivf_key_array;        // keys,   (batch_size, group_num, output_seq_length, dim)
    uint16_t* ivf_value_array;      // values, (batch_size, group_num, output_seq_length, dim)
    int64_t output_seq_length;


    WaveBufferGPU(
        int batch_size, int group_num, int dim, 
        int nprobe, int new_nprobe, int block_size, 
        int final_n_centroids, int buffer_size, 
        int capacity, int threads, MyThreadPool* pool
    ) : batch_size(batch_size), group_num(group_num), dim(dim), 
        nprobe(nprobe), block_size(block_size), final_n_centroids(final_n_centroids), 
        buffer_size(buffer_size), capacity(capacity), pool_(pool)
    {
        batch_groups = batch_size * group_num;

        cudaGetDevice(&device_id);  // get current device, assume use torch.cuda.set_device() to set device

        // count valid threads and groups per thread
        int min_groups_per_thread = 1;
        num_threads = std::min(threads, (batch_groups + min_groups_per_thread - 1) / min_groups_per_thread);
        groups_per_thread = (batch_groups + num_threads - 1) / num_threads;

        set_nullptr();

        last_seq_lengths = new int[batch_groups];
        std::fill(last_seq_lengths, last_seq_lengths + batch_groups, 0);
        last_n_centroids = 0;

        cluster_descriptors = nullptr;
        cluster_descriptors_gpu = nullptr;
        caches = nullptr;
        cache_block_status = nullptr;
        if (final_n_centroids > 0) {
            // store descriptor of each cluster, allocate CPU pin memory
            cudaError_t err = cudaHostAlloc((void**)&cluster_descriptors, 
                                            sizeof(ClusterDescriptorGPU) * batch_groups * final_n_centroids,
                                            cudaHostAllocMapped);
            if (err != cudaSuccess) {
                printf("Error code: %s\n", cudaGetErrorString(err));
                throw std::runtime_error("CUDA malloc failed for cluster_descriptors in WaveBufferGPU");
                return;
            }
            for (int i = 0; i < batch_groups * final_n_centroids; ++i) { // initialize
                new(&cluster_descriptors[i]) ClusterDescriptorGPU();
            }

            // store descriptor of each cluster, allocate GPU memory
            err = cudaMalloc((void**)&cluster_descriptors_gpu, 
                             sizeof(ClusterDescriptorGPU) * batch_groups * final_n_centroids);
            if (err != cudaSuccess) {
                printf("Error code: %s\n", cudaGetErrorString(err));
                cudaFreeHost(cluster_descriptors);  // Free previously allocated memory
                throw std::runtime_error("CUDA malloc failed for cluster_descriptors_gpu in WaveBufferGPU");
                return;
            }

            // prepare caches, allocate GPU memory
            err = cudaMalloc((void**)&caches, sizeof(BufferManagerGPU) * batch_groups);
            if (err != cudaSuccess) {
                printf("Error code: %s\n", cudaGetErrorString(err));
                cudaFreeHost(cluster_descriptors);  // Free previously allocated memory
                cudaFree(cluster_descriptors_gpu);
                throw std::runtime_error("CUDA malloc failed for caches in WaveBufferGPU");
                return;
            }

            // allocate status buffer for cache, allocate GPU memory
            err = cudaMalloc((void**)&cache_block_status, batch_groups * capacity * sizeof(int));
            if (err != cudaSuccess) {
                printf("Error code: %s\n", cudaGetErrorString(err));
                cudaFreeHost(cluster_descriptors);  // Free previously allocated memory
                cudaFree(cluster_descriptors_gpu);
                cudaFree(caches);
                throw std::runtime_error("CUDA malloc failed for cache_block_status in WaveBufferGPU");
                return;
            }
            cudaMemset(cache_block_status, 0, batch_groups * capacity * sizeof(int));
            
            // init cache
            cudaStream_t stream = at::cuda::getCurrentCUDAStream();
            init_kernel<<<batch_groups, 8, 0, stream>>>(
                caches, capacity, block_size, buffer_size, cache_block_status
            );
            cudaDeviceSynchronize();
        }
    }

    ~WaveBufferGPU() {
        int prev_device;
        cudaGetDevice(&prev_device);  // get current device
        cudaSetDevice(device_id);  // set to the device of this class to free memory

        set_nullptr();

        if (last_seq_lengths != nullptr) {
            delete[] last_seq_lengths;
            last_seq_lengths = nullptr;
        }

        if (cluster_descriptors_gpu != nullptr) {
            cudaFree(cluster_descriptors_gpu);
            cluster_descriptors_gpu = nullptr;
        }
        
        // Free all GPU block ID pools
        for (int* pool : block_ids_pools) {
            if (pool != nullptr) {
                cudaFree(pool);
            }
        }
        block_ids_pools.clear();

        if (cluster_descriptors != nullptr) {
            cudaFreeHost(cluster_descriptors);
            cluster_descriptors = nullptr;
        }

        if (cache_block_status != nullptr) {
            cudaFree(cache_block_status);
            cache_block_status = nullptr;
        }
        
        if (caches != nullptr) {
            cudaFree(caches);
            caches = nullptr;
        }

        cudaSetDevice(prev_device);  // restore previous device
    }

    void set_nullptr() {
        ivf_key_array = nullptr;
        ivf_value_array = nullptr;

        input_key_ptr = nullptr;
        input_value_ptr = nullptr;
        clusters_ptr = nullptr;
        cluster_size_ptr = nullptr;

        searched_clusters_ptr = nullptr;

        hit_block_ids = nullptr;
        hit_block_sizes = nullptr;
        hit_block_sizes_cumsum = nullptr;
        hit_block_nums = nullptr;

        miss_block_ids = nullptr;
        miss_block_sizes = nullptr;
        miss_block_sizes_cumsum = nullptr;
        miss_block_nums = nullptr;

        update_buffer_indices = nullptr;
        update_block_sizes = nullptr;
        update_cache_indices = nullptr;
        update_block_nums = nullptr;
    }

    void set_indices(
        torch::Tensor& hit_block_ids_tensor,
        torch::Tensor& hit_block_sizes_tensor,
        const std::optional<torch::Tensor>& hit_block_sizes_cumsum_tensor,
        torch::Tensor& hit_block_nums_tensor,

        torch::Tensor& miss_block_ids_tensor,
        torch::Tensor& miss_block_sizes_tensor,
        const std::optional<torch::Tensor>& miss_block_sizes_cumsum_tensor,
        torch::Tensor& miss_block_nums_tensor,

        const std::optional<torch::Tensor>& update_buffer_indices_tensor,
        const std::optional<torch::Tensor>& update_block_sizes_tensor,
        torch::Tensor& update_cache_indices_tensor,
        torch::Tensor& update_block_nums_tensor,

        torch::Tensor& searched_clusters
    ) {
        hit_block_ids = static_cast<int*>(hit_block_ids_tensor.data_ptr<int32_t>());
        hit_block_sizes = static_cast<int*>(hit_block_sizes_tensor.data_ptr<int32_t>());
        hit_block_sizes_cumsum = hit_block_sizes_cumsum_tensor ? hit_block_sizes_cumsum_tensor->data_ptr<int32_t>() : nullptr;
        hit_block_nums = static_cast<int*>(hit_block_nums_tensor.data_ptr<int32_t>());
        // AT_ASSERT(hit_block_ids_tensor.size(-1) == buffer_size, "Wrong hit block ids size.");
        // AT_ASSERT(hit_block_sizes_tensor.size(-1) == buffer_size, "Wrong hit block sizes size.");
        // AT_ASSERT(hit_block_sizes_cumsum_tensor.size(-1) == buffer_size, "Wrong hit block sizes cumsum size.");

        miss_block_ids = static_cast<int*>(miss_block_ids_tensor.data_ptr<int32_t>());
        miss_block_sizes = static_cast<int*>(miss_block_sizes_tensor.data_ptr<int32_t>());
        miss_block_sizes_cumsum = miss_block_sizes_cumsum_tensor ? miss_block_sizes_cumsum_tensor->data_ptr<int32_t>() : nullptr;
        miss_block_nums = static_cast<int*>(miss_block_nums_tensor.data_ptr<int32_t>());
        // AT_ASSERT(miss_block_ids_tensor.size(-1) == buffer_size, "Wrong miss block ids size.");
        // AT_ASSERT(miss_block_sizes_tensor.size(-1) == buffer_size, "Wrong miss block sizes size.");
        // AT_ASSERT(miss_block_sizes_cumsum_tensor.size(-1) == buffer_size, "Wrong miss block sizes cumsum size.");

        update_buffer_indices = update_buffer_indices_tensor ? update_buffer_indices_tensor->data_ptr<int32_t>() : nullptr;
        update_block_sizes = update_block_sizes_tensor ? update_block_sizes_tensor->data_ptr<int32_t>() : nullptr;
        update_cache_indices = static_cast<int*>(update_cache_indices_tensor.data_ptr<int32_t>());
        update_block_nums = static_cast<int*>(update_block_nums_tensor.data_ptr<int32_t>());
        // AT_ASSERT(update_buffer_indices_tensor.size(-1) == buffer_size, "Wrong update buffer indices size.");
        // AT_ASSERT(update_block_sizes_tensor.size(-1) == buffer_size, "Wrong update block sizes size.");
        // AT_ASSERT(update_cache_indices_tensor.size(-1) == buffer_size, "Wrong update cache indices size.");

        searched_clusters_ptr = static_cast<int64_t*>(searched_clusters.data_ptr<int64_t>());
        searched_clusters_stride = searched_clusters.stride(0);
        // AT_ASSERT(searched_clusters.size(-1) == nprobe, "Wrong searched clusters size.");
    }

    void set_kv(
        torch::Tensor& ivf_key_tensor,      // (batch_size, group_num, output_seq_len, dim)
        torch::Tensor& ivf_value_tensor,    // (batch_size, group_num, output_seq_len, dim)
        torch::Tensor& input_keys,          // (groups, input_seq_len, dim)
        torch::Tensor& input_values         // (groups, input_seq_len, dim)
    ) {
        if (ivf_key_tensor.dtype() == torch::kFloat16) {     // fp16
            ivf_key_array = reinterpret_cast<uint16_t*>(ivf_key_tensor.data_ptr<at::Half>());
            ivf_value_array = reinterpret_cast<uint16_t*>(ivf_value_tensor.data_ptr<at::Half>());
            input_key_ptr = reinterpret_cast<uint16_t*>(input_keys.data_ptr<at::Half>());
            input_value_ptr = reinterpret_cast<uint16_t*>(input_values.data_ptr<at::Half>());
        } else {    // bf16
            ivf_key_array = reinterpret_cast<uint16_t*>(ivf_key_tensor.data_ptr<at::BFloat16>());
            ivf_value_array = reinterpret_cast<uint16_t*>(ivf_value_tensor.data_ptr<at::BFloat16>());
            input_key_ptr = reinterpret_cast<uint16_t*>(input_keys.data_ptr<at::BFloat16>());
            input_value_ptr = reinterpret_cast<uint16_t*>(input_values.data_ptr<at::BFloat16>());
        }
        output_seq_length = ivf_key_tensor.size(2);
        input_seq_length = input_keys.size(1);
    }

    void move_to_gpu(int start_idx, int copy_num) {
        int prev_device;
        cudaGetDevice(&prev_device);
        cudaSetDevice(device_id);  // ensure stream belongs to the device owning cluster_descriptors_gpu
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        for (int i = 0; i < batch_groups; ++i) {
            cudaMemcpyAsync(cluster_descriptors_gpu + i * final_n_centroids + start_idx, 
                            cluster_descriptors + i * final_n_centroids + start_idx, 
                            sizeof(ClusterDescriptorGPU) * copy_num, cudaMemcpyHostToDevice, stream);
        }
        cudaStreamSynchronize(stream);
        cudaSetDevice(prev_device);
    }

    void allocate_block_ids_pool() {
        block_ids_pool_current = nullptr;
        if (capacity == 0) return;
        
        // Pre-allocate a single GPU memory pool for all GPUBlockIDs in this construction round.
        int prev_device;
        cudaGetDevice(&prev_device);
        cudaSetDevice(device_id);

        per_group_pool_offset.resize(process_groups + 1);
        per_group_pool_offset[0] = 0;
        for (int idx = 0; idx < process_groups; ++idx) {
            int* invlists_size = cluster_size_ptr + idx * n_centroids;
            int64_t group_blocks = 0;
            for (int i = 0; i < n_centroids; ++i) {
                int list_size = invlists_size[i];
                if (list_size > 0)
                    group_blocks += (list_size + block_size - 1) / block_size;
            }
            per_group_pool_offset[idx + 1] = per_group_pool_offset[idx] + group_blocks;
        }

        int64_t total_blocks = per_group_pool_offset[process_groups];
        if (total_blocks > 0) {
            cudaError_t err = cudaMalloc((void**)&block_ids_pool_current, total_blocks * sizeof(int));
            if (err != cudaSuccess) {
                printf("Error code: %s\n", cudaGetErrorString(err));
                cudaSetDevice(prev_device);
                throw std::runtime_error("CUDA malloc failed for block_ids_pool in WaveBufferGPU");
            }
            block_ids_pools.push_back(block_ids_pool_current);
        }

        cudaSetDevice(prev_device);
    }

    // organize KV cache in cluster order
    void construct_func(
        void* para
        // clusters_ptr: (groups, n_centroids, max_cluster_size)
        // cluster_size_ptr: (groups, n_centroids)
    ) {
        int thread_idx = reinterpret_cast<std::intptr_t>(para);
        int _start = thread_idx * construct_groups_per_thread;
        int _end = std::min((thread_idx + 1) * construct_groups_per_thread, process_groups);

        for (int idx = _start; idx < _end; ++idx) {
            auto cluster_descriptors_group = cluster_descriptors + (current_start_batch * group_num + idx) * static_cast<int64_t>(final_n_centroids) + last_n_centroids;    // start from last_n_centroids
            int* invlists = clusters_ptr + static_cast<int64_t>(idx) * n_centroids * max_cluster_size;
            int* invlists_size = cluster_size_ptr + idx * n_centroids;
            uint16_t* values = input_value_ptr + idx * input_seq_length * dim;
            uint16_t* keys = input_key_ptr + idx * input_seq_length * dim;
            uint16_t* parse_key = ivf_key_array + (current_start_batch * group_num + idx) * output_seq_length * dim;
            uint16_t* parse_value = ivf_value_array + (current_start_batch * group_num + idx) * output_seq_length * dim;

            // Use pre-allocated pool for GPUBlockIDs
            int* group_pool_base = block_ids_pool_current ? block_ids_pool_current + per_group_pool_offset[idx] : nullptr;
            int local_pool_offset = 0;

            // organize keys & values by clusters
            int start_idx = last_seq_lengths[current_start_batch * group_num + idx];
            for (int i = 0; i < n_centroids; ++i) {
                int list_size = invlists_size[i];  // actual list size, count by vectors
                // calculate the number of blocks for this cluster
                const int block_num = (list_size + block_size - 1) / block_size;

                // initialize the cluster descriptor
                cluster_descriptors_group[i].inBlockCache = false;
                if (block_num > 0 && group_pool_base) {
                    cluster_descriptors_group[i].GPUBlockIDs = group_pool_base + local_pool_offset;
                    local_pool_offset += block_num;
                } else {
                    cluster_descriptors_group[i].GPUBlockIDs = nullptr;
                }
                cluster_descriptors_group[i].CPUStartIndex = start_idx;
                cluster_descriptors_group[i].BlockNum = block_num;
                cluster_descriptors_group[i].LastBlockSize = list_size % block_size == 0 ? block_size : list_size % block_size;
                cluster_descriptors_group[i].CLOCK_bit = false;
                cluster_descriptors_group[i].lock = 0;

                // copy KV vectors
                for (int j = 0; j < list_size; ++j) {
                    int kv_id = invlists[static_cast<int64_t>(i) * max_cluster_size + j];
                    memcpy(parse_value + static_cast<int64_t>(start_idx + j) * dim, values + static_cast<int64_t>(kv_id) * dim, dim * sizeof(uint16_t));
                    memcpy(parse_key + static_cast<int64_t>(start_idx + j) * dim, keys + static_cast<int64_t>(kv_id) * dim, dim * sizeof(uint16_t));
                }

                start_idx += list_size;
            }
            // set current sequence length for this group
            last_seq_lengths[current_start_batch * group_num + idx] = start_idx;
        }
    }

    void para_construct() {
        allocate_block_ids_pool();  // single cudaMalloc for all groups' GPUBlockIDs

        // calculate valid threads and groups per thread
        int used_threads = std::min(num_threads, process_groups);
        construct_groups_per_thread = (process_groups + used_threads - 1) / used_threads;

        // submit construction job
        pool_->LockQueue();
        for (int i = 0; i < used_threads; ++i) {
            pool_->QueueJobWOLock([this](void* para) { return this->construct_func(para); }, 
                                  reinterpret_cast<void*>(static_cast<std::intptr_t>(i)));
        }
        pool_->AddNumTask(used_threads);
        pool_->UnlockQueue();
        pool_->NotifyAll();
    }

    // organize the keys & values by clustering results asynchronously
    void async_construction(
        torch::Tensor& clusters,        // token id of each clusters, (groups, n_centroids, max_cluster_size), cpu int
        torch::Tensor& cluster_size,    // cluster size of each clusters, (groups, n_centroids), cpu int
        int start_bdx
    ) {
        clusters_ptr = static_cast<int*>(clusters.data_ptr<int>());
        cluster_size_ptr = static_cast<int*>(cluster_size.data_ptr<int>());
        process_groups = clusters.size(0);
        n_centroids = clusters.size(1);
        max_cluster_size = clusters.size(2);
        current_start_batch = start_bdx;

        // submit job to thread pool
        pool_->LockQueue();
        pool_->QueueJobWOLock([this](void* para) { return this->para_construct(); }, nullptr);
        pool_->AddNumTask(1);
        pool_->UnlockQueue();
        pool_->NotifyOne();

        return;
    }

    void construction_sync() {
        // wait for construction finish
        pool_->Wait();
        // move cluster descriptors to GPU when finish all batches
        if (current_start_batch + process_groups / group_num == batch_size) {
            last_n_centroids = n_centroids;
            move_to_gpu(0, final_n_centroids);
        }
        return;
    }

    // organize new keys & values by clustering results and append to the end of current organized KV cache
    void update_kv(
        torch::Tensor& update_keys,         // (batch_groups, update_seq_len, dim)
        torch::Tensor& update_values,       // (batch_groups, update_seq_len, dim)
        torch::Tensor& clusters,            // key id of each clusters, (batch_groups, update_n_centroids, max_cluster_size), cpu int tensor
        torch::Tensor& cluster_size,        // cluster size of all clusters list, (batch_groups, update_n_centroids), cpu int tensor
        torch::Tensor& searched_clusters    // new searched cluster ids
    ) {
        if (update_keys.dtype() == torch::kFloat16) {     // fp16
            input_key_ptr = reinterpret_cast<uint16_t*>(update_keys.data_ptr<at::Half>());
            input_value_ptr = reinterpret_cast<uint16_t*>(update_values.data_ptr<at::Half>());
        } else {    // bf16
            input_key_ptr = reinterpret_cast<uint16_t*>(update_keys.data_ptr<at::BFloat16>());
            input_value_ptr = reinterpret_cast<uint16_t*>(update_values.data_ptr<at::BFloat16>());
        }
        input_seq_length = update_keys.size(1);

        clusters_ptr = static_cast<int*>(clusters.data_ptr<int>());
        cluster_size_ptr = static_cast<int*>(cluster_size.data_ptr<int>());
        n_centroids = clusters.size(1);
        max_cluster_size = clusters.size(2);

        process_groups = batch_groups;
        construct_groups_per_thread = groups_per_thread;
        current_start_batch = 0;

        allocate_block_ids_pool();  // single cudaMalloc for all groups' GPUBlockIDs

        // submit update tasks
        pool_->LockQueue();
        for (int i = 0; i < num_threads; ++i) {
            pool_->QueueJobWOLock([this](void* para) { return this->construct_func(para); }, 
                                  reinterpret_cast<void*>(static_cast<std::intptr_t>(i)));
        }
        pool_->AddNumTask(num_threads);
        pool_->UnlockQueue();
        pool_->NotifyAll();
        pool_->Wait();  // sync

        // move cluster descriptors to GPU
        move_to_gpu(last_n_centroids, n_centroids);
        
        // update current number of clusters
        last_n_centroids += n_centroids;

        // update the searched clusters pointer
        searched_clusters_ptr = static_cast<int64_t*>(searched_clusters.data_ptr<int64_t>());
        searched_clusters_stride = searched_clusters.stride(0);
        nprobe = searched_clusters.size(1);
    }


    void batch_access() {
        const int maxSMBytes = (nprobe + 8) * sizeof(int) + (2 * nprobe + 2) * sizeof(int64_t);
        access_stream = at::cuda::getCurrentCUDAStream();
        cudaFuncSetAttribute(batch_access_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, maxSMBytes);

        // Increase threads per block on long-context workloads (large nprobe/capacity)
        const int threads = (nprobe >= 256) ? (batch_groups <= 32 ? 1024 : 512) : 256;
        batch_access_kernel<<<batch_groups, threads, maxSMBytes, access_stream>>>(
            caches, cluster_descriptors_gpu, searched_clusters_ptr,
            hit_block_ids, hit_block_sizes, hit_block_sizes_cumsum, hit_block_nums,
            miss_block_ids, miss_block_sizes, miss_block_sizes_cumsum, miss_block_nums,
            update_cache_indices, update_block_sizes, update_buffer_indices, update_block_nums,
            final_n_centroids, last_n_centroids, searched_clusters_stride, nprobe, buffer_size);
    }

    void sync() {
        cudaStreamSynchronize(access_stream);
        return;
    }

};

namespace py = pybind11;


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<WaveBufferGPU>(m, "WaveBufferGPU")
        .def(py::init<int, int, int, int, int, int, int, int, int, int, MyThreadPool*>(),
             py::arg("batch_size"), py::arg("group_num"), py::arg("dim"), py::arg("nprobe"), py::arg("new_nprobe"),
             py::arg("block_size"), py::arg("final_n_centroids"), py::arg("buffer_size"), py::arg("capacity"), 
             py::arg("threads"), py::arg("pool"))
        .def("set_indices", &WaveBufferGPU::set_indices, 
            py::arg("hit_block_ids"), py::arg("hit_block_sizes"), py::arg("hit_block_sizes_cumsum"), py::arg("hit_block_nums"),
            py::arg("miss_block_ids"), py::arg("miss_block_sizes"), py::arg("miss_block_sizes_cumsum"), py::arg("miss_block_nums"),
            py::arg("update_buffer_indices"), py::arg("update_block_sizes"), py::arg("update_cache_indices"), py::arg("update_block_nums"), 
            py::arg("searched_clusters"))
        .def("set_kv", &WaveBufferGPU::set_kv, 
            py::arg("ivf_key"), py::arg("ivf_value"), py::arg("input_keys"), py::arg("input_values"))
        .def("async_construction", &WaveBufferGPU::async_construction, 
            py::arg("clusters"), py::arg("cluster_size"), py::arg("start_bdx"))
        .def("construction_sync", &WaveBufferGPU::construction_sync)
        .def("update_kv", &WaveBufferGPU::update_kv, 
            py::arg("update_keys"), py::arg("update_values"), py::arg("clusters"), py::arg("cluster_size"), py::arg("searched_clusters"))
        .def("batch_access", &WaveBufferGPU::batch_access)
        .def("sync", &WaveBufferGPU::sync);

    m.def("empty_pinned", &empty_pinned, "Allocate hugepage-backed pinned CPU tensor",
          py::arg("size"), py::arg("dtype"), py::arg("portable") = true);

    py::class_<MyThreadPool>(m, "MyThreadPool")
        .def(py::init<>());

    py::class_<ThreadPool>(m, "ThreadPool")
        .def(py::init<int>())
        .def("get", &ThreadPool::get, py::return_value_policy::reference);
}