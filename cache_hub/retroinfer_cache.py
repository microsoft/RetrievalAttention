import math
import torch
from flash_attn import flash_attn_with_kvcache
from retroinfer_kernels import ThreadPool, WaveBufferGPU, empty_pinned
from retroinfer_kernels import batch_gemm_softmax, attention_num_splits, fused_sparse_attention, reorganize_vectors, select_cluster_pages

from .cache import KV_Cache
from .kmeans import segment_k_means


class retroinfer_cache(KV_Cache):
    """
    A class representing the KV Cache of RetroInferV2.
    """

    def __init__(
        self,
        valid_start,    # numpy array of valid start positions for each sample in the batch
        layer_num: int,
        batch_size: int,
        max_length: int,
        num_key_value_heads: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        layer_mapping: dict,
        max_new_length: int,
        static_pattern_start: int,
        static_pattern_end: int,
        core: int,
        n_centroids: int,
        n_segment: int,
        pages_per_cluster: int,     # 1 cluster = 2 pages = 2 * 8 vectors
        retrieval_budget: float,
        estimation_budget: float,
        cache_ratio: float,         # ratio of cache size to sequence length
        buffer_cluster_num: int,    # number of clusters in the buffer
        use_cuda_graph: bool,
        prefill_bsz: int,
        num_gpus: int,
        no_offload=None
    ) -> None:
        super().__init__(layer_num, batch_size, max_length, num_key_value_heads, num_heads, head_dim, dtype, layer_mapping, prefill_bsz, num_gpus)
        self.device_list = sorted(set(self.layer_mapping.values()), key=lambda x: int(x.split(':')[-1]))

        # constant values
        self.RSQRT_DIM = 1.0 / math.sqrt(self.head_dim)
        self.DTYPE_MIN = torch.finfo(self.dtype).min

        self.valid_start_list = valid_start

        self.static_pattern_start = static_pattern_start
        self.static_pattern_end = static_pattern_end
        self.static_pattern_total = self.static_pattern_start + self.static_pattern_end

        self.group_size = self.num_heads // self.kv_head
        self.batch_groups = self.batch_size * self.kv_head

        self.page_size = 8
        self.pages_per_cluster = pages_per_cluster
        avg_cluster_size = pages_per_cluster * self.page_size
        self.UPDATE_SEGMENT = 1024   # update segment size
        self.UPDATE_CENTROIDS = max(round(self.UPDATE_SEGMENT/avg_cluster_size) // 8 * 8, 8)  # must be divisible by 8
        self.UPDATE_NPROBE = min(max(round(self.UPDATE_CENTROIDS * retrieval_budget), 1), self.UPDATE_CENTROIDS)  # retrieval clusters per update segment
        self.UPDATE_ES = min(max(round(self.UPDATE_CENTROIDS * estimation_budget), 1), self.UPDATE_CENTROIDS - self.UPDATE_NPROBE)  # estimation clusters per update segment

        self.BUILD_SEGMENT = 8192 if self.batch_size < 8 else self.UPDATE_SEGMENT   # min length to build index when prefilling
        assert self.BUILD_SEGMENT >= self.UPDATE_SEGMENT, "BUILD_SEGMENT should be >= UPDATE_SEGMENT"
        self.BUILD_CENTROIDS = max(round(self.BUILD_SEGMENT/avg_cluster_size) // 8 * 8, 8)  # must be divisible by 8
        self.BUILD_NPROBE = min(max(round(self.BUILD_CENTROIDS * retrieval_budget), 1), self.BUILD_CENTROIDS)  # retrieval clusters for the first decode-time build
        self.BUILD_ES = min(max(round(self.BUILD_CENTROIDS * estimation_budget), 1), self.BUILD_CENTROIDS - self.BUILD_NPROBE)  # estimation clusters for the first decode-time build

        # whether to build index when prefilling, update index when decoding
        self.input_length = self.max_length - max_new_length  # prompt length
        actual_gen_len = max_new_length - 1  # exclude the first token generated during prefilling
        assert actual_gen_len >= 0, f"Decoding generation length({actual_gen_len}) should be larger than or equal to 0"
        if self.input_length <= 0:
            raise ValueError(f"input length({self.input_length}) should be larger than 0")
        elif self.input_length < self.static_pattern_total + self.BUILD_SEGMENT:
            # Input is too short to build the index during prefill.
            self.build_index_when_prefilling = False
            # Only trigger index update when input + output exceed BUILD_SEGMENT.
            self.will_update_index = (self.input_length-self.static_pattern_total+actual_gen_len) > self.BUILD_SEGMENT
            # update threshold for self.static_pattern_total
            self.THRESHOLD = self.static_pattern_start + self.static_pattern_end + self.BUILD_SEGMENT
            # Set the steady zone and list size and index parameters
            if self.will_update_index:
                remaining = self.input_length + actual_gen_len - self.THRESHOLD
                n_updates = (remaining - 1) // self.UPDATE_SEGMENT
                static_stride = self.static_pattern_total + min(remaining, self.UPDATE_SEGMENT)
                list_stride = self.BUILD_SEGMENT + n_updates * self.UPDATE_SEGMENT
                self.n_centroids_new = self.BUILD_CENTROIDS + n_updates * self.UPDATE_CENTROIDS
                self.nprobe_new = self.BUILD_NPROBE + n_updates * self.UPDATE_NPROBE
                self.es_cluster_num_new = self.BUILD_ES + n_updates * self.UPDATE_ES
            else:
                # Not update index at all, fall back to full attention.
                static_stride = self.input_length + actual_gen_len
                list_stride = 0
                self.n_centroids_new = 0
                self.nprobe_new = 0
                self.es_cluster_num_new = 0
        else:
            self.build_index_when_prefilling = True
            # Only trigger index update when output exceed UPDATE_SEGMENT
            self.will_update_index = actual_gen_len > self.UPDATE_SEGMENT
            # update threshold for self.static_pattern_total
            self.THRESHOLD = self.static_pattern_start + self.static_pattern_end + self.UPDATE_SEGMENT
            # Set the steady zone and list size and index parameters
            if self.will_update_index:
                n_updates = (actual_gen_len-1) // self.UPDATE_SEGMENT
                static_stride = self.UPDATE_SEGMENT + self.static_pattern_total
                list_stride = self.input_length - self.static_pattern_total + n_updates * self.UPDATE_SEGMENT
                self.n_centroids_new = n_updates * self.UPDATE_CENTROIDS
                self.nprobe_new = n_updates * self.UPDATE_NPROBE
                self.es_cluster_num_new = n_updates * self.UPDATE_ES
            else:
                static_stride = actual_gen_len + self.static_pattern_total
                list_stride = self.input_length - self.static_pattern_total
                self.n_centroids_new = 0
                self.nprobe_new = 0
                self.es_cluster_num_new = 0

        # index parameters
        self.n_segment = n_segment
        self.n_centroids = n_centroids if self.build_index_when_prefilling else 0
        assert self.n_centroids % math.lcm(8, self.n_segment) == 0, \
            f"n_centroids({self.n_centroids}) should be divisible by LCM of 8 and n_segment({self.n_segment})"
        # retrieve zone size (count by clusters)
        self.nprobe = max(round(self.n_centroids*retrieval_budget), 1)
        self.nprobe = min(self.nprobe, self.n_centroids)
        # estimation zone size (count by clusters)
        self.es_cluster_num = min(round(self.n_centroids*estimation_budget), self.n_centroids-self.nprobe)
        # retrieve zone + estimation zone size (count by clusters)
        self.max_compute_cluster_num = self.es_cluster_num + self.nprobe
        assert self.max_compute_cluster_num <= self.n_centroids, \
            f"max_compute_cluster_num({self.max_compute_cluster_num}) should <= n_centroids({self.n_centroids})"
        # buffer size, used to store retrieval zones, count by pages
        self.buffer_size = max(buffer_cluster_num, (self.nprobe + self.nprobe_new) * 4) * pages_per_cluster
        if not self.build_index_when_prefilling and not self.will_update_index:
            self.buffer_size = 0  # full attention only
        # Plan splits for fused attention kernel
        retrieval_rows = min(
            self.buffer_size * self.page_size,
            (self.nprobe + self.nprobe_new) * (avg_cluster_size + self.page_size // 2)
        )
        est_attn_rows = (static_stride + self.page_size - 1 + retrieval_rows
                         + self.es_cluster_num + self.es_cluster_num_new)
        self.attention_splits = {}
        for device_idx in self.device_list:
            self.attention_splits[device_idx] = attention_num_splits(self.batch_groups, self.group_size, est_attn_rows, torch.device(device_idx).index)

        # Determine whether to offload KV to CPU and set steady zone and KV list size
        if self.build_index_when_prefilling:
            self.no_offload = self.gpu_cache_fits(static_stride + list_stride) if no_offload is None else no_offload
        elif self.will_update_index:  # do not build index yet, but will update later
            gpu_list_stride = max(list_stride, self.THRESHOLD) # try to place KV on list before building the index
            self.no_offload = self.gpu_cache_fits(static_stride + gpu_list_stride) if no_offload is None else no_offload
            # first place all KV in list and split to steady zone after index built
            if self.no_offload:
                list_stride = gpu_list_stride
            # first place all KV in steady zone on GPU and offload to list after index built
            else:
                static_stride = self.THRESHOLD
        else:
            self.no_offload = True  # full attention only, keep all KV in steady zone
        self.static_stride = static_stride
        self.list_stride = list_stride

        self.sparse_attention_func = self.sparse_attention_gpu if self.no_offload else self.sparse_attention
        print(f"KV offloading: {not self.no_offload}")
        print(f"Initial n_centroids: {self.n_centroids}, nprobe: {self.nprobe}, es_cluster_num: {self.es_cluster_num}")

        # CUDA graphs
        self.use_cuda_graph = use_cuda_graph
        if self.will_update_index:   # need update when decoding
            if self.use_cuda_graph:
                print("Index will be updated during decoding, so CUDA Graph will be disabled.")
            self.use_cuda_graph = False
        elif not self.build_index_when_prefilling:  # not build index during prefilling and not update during decoding
            if self.use_cuda_graph:
                print("Input + output length too small, fall back to full attention, so CUDA Graph will be disabled.")
            self.use_cuda_graph = False
        if self.use_cuda_graph:
            self.cudagraphs = [torch.cuda.CUDAGraph() for _ in range(self.layer_num)]
        
        # calculate the GPU block cache size and compute buffer size (count by pages)
        if self.no_offload:
            self.cache_size = 0
        else:
            # input cache size
            input_cache_size = round((self.n_centroids + self.n_centroids_new) * cache_ratio) * pages_per_cluster
            # max cache size allowed by GPU memory
            max_cache_size = self.compute_cache_size()
            # choose the smaller one as the actual cache size
            self.cache_size = min(input_cache_size, max_cache_size)
            if max_cache_size < input_cache_size:
                print(f"GPU memory limited: cache size reduced from {input_cache_size} to {self.cache_size} pages.")
        print(f"Cache pages: {self.cache_size}, Buffer pages: {self.buffer_size}")

        # whether to pre-allocate GPU cache and buffer before prefilling
        # full attention only ｜ HBM is enough to allocate
        self.allocated = self.list_stride == 0 or self.pre_allocate_decision()
        print(f"Allocate buffers before prefilling: {self.allocated}")

        # steady zone keys & values
        self.steady_zone_keys = [
            torch.zeros((self.batch_size, self.kv_head, self.static_stride, self.head_dim),
                        dtype=self.dtype, device=self.layer_mapping[str(ldx)])
            for ldx in range(self.layer_num)
        ]
        self.steady_zone_values = [
            torch.zeros((self.batch_size, self.kv_head, self.static_stride, self.head_dim),
                        dtype=self.dtype, device=self.layer_mapping[str(ldx)])
            for ldx in range(self.layer_num)
        ]

        # valid seq length for each group, only used in dense attention
        self.valid_lengths_dict = {}
        if self.n_centroids == 0:
            for device_idx in self.device_list:
                self.valid_lengths_dict[device_idx] = torch.zeros((self.batch_groups), dtype=torch.int32, device=device_idx).contiguous()
            self.valid_lengths = self.valid_lengths_dict[self.layer_mapping[str(0)]]
        
        # initialize thread pool
        self.thread_pool = None
        self.wave_buffer = None
        if not self.no_offload or (self.build_index_when_prefilling and not self.allocated):
            max_groups = self.batch_groups if self.will_update_index else self.prefill_bsz*self.kv_head
            core = max(1, min(max_groups, core))
            self.thread_pool = ThreadPool(core)
            thread_pool_pointer = self.thread_pool.get()
            # initialize the Wave Buffer
            self.wave_buffer = []
            for ldx in range(self.layer_num):
                torch.cuda.set_device(self.layer_mapping[str(ldx)])
                self.wave_buffer.append(
                    WaveBufferGPU(
                        self.batch_size, self.kv_head, self.head_dim, self.nprobe, self.nprobe_new,
                        self.page_size, self.n_centroids+self.n_centroids_new, self.buffer_size,
                        self.cache_size, core, thread_pool_pointer
                    )
                )
        torch.cuda.set_device(self.layer_mapping[str(0)])

        cache_buffer_size = 0 if self.no_offload else self.buffer_size
        # pin memory for hit cluster indices (unit == page)
        self.hit_unit_idices = [
            torch.zeros((self.batch_groups, cache_buffer_size), dtype=torch.int32,
                        device=self.layer_mapping[str(ldx)]).contiguous()
            for ldx in range(self.layer_num)
        ]
        self.hit_unit_sizes = [
            torch.zeros((self.batch_groups, cache_buffer_size), dtype=torch.int32,
                        device=self.layer_mapping[str(ldx)]).contiguous()
            for ldx in range(self.layer_num)
        ]
        self.hit_num_units = [
            torch.zeros((self.batch_groups), dtype=torch.int32,
                        device=self.layer_mapping[str(ldx)]).contiguous()
            for ldx in range(self.layer_num)
        ]
        # pin memory for missing cluster indices (unit == page)
        self.miss_unit_idices = [
            torch.zeros((self.batch_groups, self.buffer_size), dtype=torch.int32,
                        device=self.layer_mapping[str(ldx)]).contiguous()
            for ldx in range(self.layer_num)
        ]
        self.miss_unit_sizes = [
            torch.zeros((self.batch_groups, self.buffer_size), dtype=torch.int32,
                        device=self.layer_mapping[str(ldx)]).contiguous()
            for ldx in range(self.layer_num)
        ]
        self.miss_num_units = [
            torch.zeros((self.batch_groups), dtype=torch.int32,
                        device=self.layer_mapping[str(ldx)]).contiguous()
            for ldx in range(self.layer_num)
        ]
        # pin memory for cache update cluster indices (unit == page)
        self.update_cache_indices = [
            torch.zeros((self.batch_groups, cache_buffer_size), dtype=torch.int32,
                        device=self.layer_mapping[str(ldx)]).contiguous()
            for ldx in range(self.layer_num)
        ]
        self.update_num_units = [
            torch.zeros((self.batch_groups), dtype=torch.int32,
                        device=self.layer_mapping[str(ldx)]).contiguous()
            for ldx in range(self.layer_num)
        ]

        self._meta_index_pools = []
        if self.allocated:  # allocate GPU block cache and meta index
            self.cache_keys, self.cache_values = [], []
            self.centroids, self.value_sum, self.centroids_mask, self.cluster_size = [], [], [], []
            self.cluster_sigma = []  # used for second-order estimation
            if self.no_offload:
                self.cluster_size_cumsum = []
            for ldx in range(self.layer_num):
                self.cache_keys.append(
                    torch.zeros((self.batch_size, self.kv_head, self.cache_size, self.page_size, self.head_dim),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.cache_values.append(
                    torch.zeros((self.batch_size, self.kv_head, self.cache_size, self.page_size, self.head_dim),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.centroids.append(
                    torch.zeros((self.batch_groups, self.n_centroids, self.head_dim),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.value_sum.append(
                    torch.zeros((self.batch_groups, self.n_centroids, self.head_dim),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.centroids_mask.append(
                    torch.zeros((self.batch_groups, self.n_centroids),
                                dtype=torch.bool, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.cluster_size.append(
                    torch.zeros((self.batch_groups, self.n_centroids),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.cluster_sigma.append(
                    torch.zeros((self.batch_groups, self.n_centroids, self.head_dim),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                if self.no_offload:
                    self.cluster_size_cumsum.append(
                        torch.zeros((self.batch_groups, self.n_centroids+1), dtype=torch.int32,
                                    device=self.layer_mapping[str(ldx)]).contiguous()
                    )
            self.allocate_computation_buffer()
        else:  # allocate meta index in CPU, will move to GPU after prefilling
            self.centroids = [None] * self.layer_num
            self.value_sum = [None] * self.layer_num
            self.cluster_sigma = [None] * self.layer_num
            # each layer's meta index size in bytes
            layer_meta_bytes = 3 * self.batch_groups * self.n_centroids * self.head_dim * torch.empty((), dtype=self.dtype).element_size()
            # maximum number of layers that can fit in a single pinned pool without exceeding 128 GiB
            max_layers_per_pool = max(1, 128 * 1024**3 // max(layer_meta_bytes, 1))
            # each device allocates its own scoped pinned pool for its layers
            for device_idx in self.device_list:
                dev_layers = [ldx for ldx in range(self.layer_num) if self.layer_mapping[str(ldx)] == device_idx]
                with torch.cuda.device(device_idx):
                    for start in range(0, len(dev_layers), max_layers_per_pool):
                        chunk_layers = dev_layers[start:start + max_layers_per_pool]
                        pool = empty_pinned(
                            (len(chunk_layers), 3, self.batch_groups, self.n_centroids, self.head_dim),
                            dtype=self.dtype, portable=False,
                        )
                        self._meta_index_pools.append(pool)
                        for i, ldx in enumerate(chunk_layers):
                            self.centroids[ldx] = pool[i, 0]
                            self.value_sum[ldx] = pool[i, 1]
                            self.cluster_sigma[ldx] = pool[i, 2]
            
            self.centroids_mask = [
                torch.zeros((self.batch_groups, self.n_centroids),
                            dtype=torch.bool, device="cpu").contiguous()
                for _ in range(self.layer_num)
            ]
            self.cluster_size = [
                torch.zeros((self.batch_groups, self.n_centroids),
                            dtype=self.dtype, device="cpu").contiguous()
                for _ in range(self.layer_num)
            ]
            if self.no_offload:
                self.cluster_size_cumsum = [
                    torch.zeros((self.batch_groups, self.n_centroids+1), dtype=torch.int32, device="cpu").contiguous()
                    for _ in range(self.layer_num)
                ]

        # layer-share cpu pin memory, transfer gpu KVs to cpu for segmented clustering, used during prefill phase
        if self.build_index_when_prefilling and self.wave_buffer is not None:
            self.offload_keys = empty_pinned(
                (self.prefill_bsz*self.kv_head, self.input_length-self.static_pattern_total, self.head_dim),
                dtype=self.dtype
            )
            self.offload_values = empty_pinned(
                (self.prefill_bsz*self.kv_head, self.input_length-self.static_pattern_total, self.head_dim),
                dtype=self.dtype
            )

        # layer-share cpu pin memory, offload newly generated KVs to cpu for segmented clustering
        if self.will_update_index and not self.no_offload:
            # Already built index during prefill, allocate offload buffers for update if needed
            if self.build_index_when_prefilling:
                self.offload_update_keys = empty_pinned((self.batch_groups, self.UPDATE_SEGMENT, self.head_dim), dtype=self.dtype)
                self.offload_update_values = empty_pinned((self.batch_groups, self.UPDATE_SEGMENT, self.head_dim), dtype=self.dtype)
            # Require index build during decoding
            else:
                self.offload_build_keys = empty_pinned((self.batch_groups, self.BUILD_SEGMENT, self.head_dim), dtype=self.dtype)
                self.offload_build_values = empty_pinned((self.batch_groups, self.BUILD_SEGMENT, self.head_dim), dtype=self.dtype)
                # Have at least two index updates
                if self.input_length + actual_gen_len > self.THRESHOLD + self.UPDATE_SEGMENT:
                    if self.BUILD_SEGMENT != self.UPDATE_SEGMENT:
                        self.offload_update_keys = empty_pinned((self.batch_groups, self.UPDATE_SEGMENT, self.head_dim), dtype=self.dtype)
                        self.offload_update_values = empty_pinned((self.batch_groups, self.UPDATE_SEGMENT, self.head_dim), dtype=self.dtype)
                    else:
                        self.offload_update_keys = self.offload_build_keys
                        self.offload_update_values = self.offload_build_values           

        # allocate memory to store cluster-formatted KV cache
        self._kv_pools = []
        if self.no_offload and self.allocated:
            self.list_keys = [
                torch.empty((self.batch_size, self.kv_head, self.list_stride, self.head_dim),
                            dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                for ldx in range(self.layer_num)
            ]
            self.list_values = [
                torch.empty((self.batch_size, self.kv_head, self.list_stride, self.head_dim),
                            dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                for ldx in range(self.layer_num)
            ]
        else:
            # Allocate each GPU's layers in device-scoped hugepage-backed pinned pools capped at <=128 GiB 
            # per registration while keeping every layer's KV tensor strictly inside one contiguous registration.
            self.list_keys = [None] * self.layer_num
            self.list_values = [None] * self.layer_num
            # each layer's K/V tensor size in bytes
            layer_kv_bytes = 2 * self.batch_size * self.kv_head * self.list_stride * self.head_dim * torch.empty((), dtype=self.dtype).element_size()
            # maximum number of layers that can fit in a single pinned pool without exceeding 128 GiB
            max_layers_per_pool = max(1, 128 * 1024**3 // max(layer_kv_bytes, 1))
            # each device allocates its own scoped pinned pool for its layers
            for device_idx in self.device_list:
                dev_layers = [ldx for ldx in range(self.layer_num) if self.layer_mapping[str(ldx)] == device_idx]
                with torch.cuda.device(device_idx):
                    for start in range(0, len(dev_layers), max_layers_per_pool):
                        chunk_layers = dev_layers[start:start + max_layers_per_pool]
                        pool = empty_pinned(
                            (len(chunk_layers), 2, self.batch_size, self.kv_head, self.list_stride, self.head_dim),
                            dtype=self.dtype,
                            portable=False,
                        )
                        self._kv_pools.append(pool)
                        for i, ldx in enumerate(chunk_layers):
                            self.list_keys[ldx] = pool[i, 0]
                            self.list_values[ldx] = pool[i, 1]
        
        # set keys & values pointers in the wave buffer
        if self.wave_buffer is not None:
            for ldx in range(self.layer_num):
                if self.build_index_when_prefilling:
                    self.wave_buffer[ldx].set_kv(self.list_keys[ldx], self.list_values[ldx], self.offload_keys, self.offload_values)
                elif self.will_update_index:
                    self.wave_buffer[ldx].set_kv(self.list_keys[ldx], self.list_values[ldx], self.offload_build_keys, self.offload_build_values)

        # create per-device streams and events for async offloading
        self.copystreams = {}
        self.mainevents = {}
        self.copyevents = {}
        if self.wave_buffer is not None:
            for device_idx in self.device_list:
                with torch.cuda.device(device_idx):
                    self.copystreams[device_idx] = torch.cuda.Stream()
                    self.mainevents[device_idx] = torch.cuda.Event()
                    self.copyevents[device_idx] = torch.cuda.Event()
        
        # set decoding attention function
        self.index_built = False
        self.attn_func = self.dense_attention


    # --------------------------------------------------
    # GPU memory check
    #---------------------------------------------------

    def gpu_cache_fits(self, kv_stride: int):
        """Check whether resident KV, index and buffers fit on every GPU."""
        # Maximum number of centroids, including index updates
        total_n_centroids = self.n_centroids + self.n_centroids_new
        # Maximum number of clusters in retrieval and estimation zones, including index updates
        total_max_compute_cluster = self.max_compute_cluster_num + self.nprobe_new + self.es_cluster_num_new

        # Per-layer resident KV, in bytes.
        per_layer = self.batch_groups * (
            kv_stride * self.head_dim * 4  # K + V (fp16/bf16)
            + total_n_centroids * self.head_dim * 6  # centroids, value_sum, cluster_sigma (fp16/bf16)
            + total_n_centroids * (1 + 2)  # centroids_mask (bool) + cluster_size (fp16/bf16)
            + (total_n_centroids + 1) * 4  # int32 prefix sum with a leading zero
            + self.buffer_size * 8  # source-page offsets and sizes (two int32s per page)
            + 12  # hit, miss and update page counts (three int32s per group)
        )
        # Computation buffers are shared by all layers on each device.
        for device_idx in self.device_list:
            per_device = self.batch_groups * (
                total_n_centroids * (self.group_size * 4 + 2)  # gemm_o (fp32) + dist (fp16/bf16)
                + total_max_compute_cluster * (8 + 2)  # Top-K cI (int64) + cV (fp16/bf16)
                + self.group_size * ((total_n_centroids + 255) // 256) * 8  # norm + sum (fp32) per tile
                + self.attention_splits[device_idx] * self.group_size * (self.head_dim + 4) * 4  # fp32 workspace
                + self.group_size * self.head_dim * 4  # attn_out + query buffer
            ) + 4  # shared static_len_tensor (int32)

            n_layers = sum(1 for ldx in range(self.layer_num) if self.layer_mapping[str(ldx)] == device_idx)
            free_bytes, _ = torch.cuda.mem_get_info(device_idx)
            # Leave 10% of free memory for temporary allocations and allocator overhead.
            if per_layer * n_layers + per_device > free_bytes * 0.9:
                return False
        return True
    
    def compute_cache_size(self):
        """Compute the maximum GPU block cache size (in pages) based on available GPU memory."""
        dtype_bytes = 2  # fp16/bf16
        int32_bytes = 4
        int64_bytes = 8

        # Maximum number of centroids and retrieval+estimation zone clusters, including index updates
        total_n_centroids = self.n_centroids + self.n_centroids_new
        total_max_compute_cluster = self.max_compute_cluster_num + self.nprobe_new + self.es_cluster_num_new

        # Per-layer buffers (× n_layers on this device)
        per_layer = 0
        # steady zone KVs
        per_layer += 2 * self.batch_groups * self.static_stride * self.head_dim * dtype_bytes
        # Meta index: centroids + value_sum + cluster_sigma
        per_layer += 3 * self.batch_groups * total_n_centroids * self.head_dim * dtype_bytes
        # centroids_mask (bool, 1 byte each)
        per_layer += self.batch_groups * total_n_centroids
        # cluster_size
        per_layer += self.batch_groups * total_n_centroids * dtype_bytes
        # hit/miss page IDs and sizes, plus admission destinations
        per_layer += 5 * self.batch_groups * self.buffer_size * int32_bytes
        # hit/miss/update num_units: 3 tensors × (batch_groups,) × int32
        per_layer += 3 * self.batch_groups * int32_bytes

        # Reserve 1.0-ratio for torch/CUDA temporary usage
        ratio = 0.90
        # cache_keys + cache_values per layer: 2 × batch_groups × pages × page_size × D × dtype
        bytes_per_page = 2 * self.batch_groups * self.page_size * self.head_dim * dtype_bytes
        device_page_limits = []
        for device_idx in self.device_list:
            # Per-device shared computation buffers
            per_device = 0
            # gemm_o
            per_device += self.batch_groups * self.group_size * total_n_centroids * 4
            # norm + sum (float32)
            norm_dim = (total_n_centroids + 255) // 256
            per_device += 2 * self.batch_groups * self.group_size * norm_dim * 4
            # dist
            per_device += self.batch_groups * total_n_centroids * dtype_bytes
            # cI (int64) + cV (dtype)
            per_device += self.batch_groups * total_max_compute_cluster * (int64_bytes + dtype_bytes)
            # static_len_tensor (int32)
            per_device += int32_bytes
            # valid_lengths (int32) for each batch group
            if self.n_centroids == 0:
                per_device += self.batch_groups * int32_bytes
            # attn_out
            per_device += self.batch_size * self.num_heads * self.head_dim * dtype_bytes
            # CUDA graph used extra query_buffer
            if self.use_cuda_graph:
                per_device += self.batch_groups * self.group_size * self.head_dim * dtype_bytes
            # attention workspace (float32)
            per_device += self.batch_groups * self.attention_splits[device_idx] * self.group_size * (self.head_dim + 4) * 4
            # K/V admission buffer (dtype)
            per_device += self.buffer_size * bytes_per_page

            n_layers = sum(1 for ldx in range(self.layer_num) if self.layer_mapping[str(ldx)] == device_idx)
            # Total non-cache memory on this device
            non_cache = per_layer * n_layers + per_device
            # Get available GPU memory for this device
            free_bytes, _ = torch.cuda.mem_get_info(device_idx)
            # Compute usable memory
            usable = max(0, int(free_bytes * ratio) - non_cache)
            
            # This device needs to maintain n_layers of caches
            layer_cache_bytes = n_layers * bytes_per_page
            # Compute the number of cache pages this device can support
            device_page_limits.append(usable // layer_cache_bytes)
        # Use the tightest GPU memory limit
        max_cache_pages = min(device_page_limits)
        return max_cache_pages

    def pre_allocate_decision(self):
        """Decide whether to pre-allocate GPU cache and buffers before prefilling"""
        # Per-layer bytes for cache and buffers
        per_layer = self.batch_groups * self.head_dim * (
            2 * self.cache_size * self.page_size  # GPU block cache K + V
            + 3 * self.n_centroids  # centroids, value_sum, cluster_sigma
            + 2 * self.static_stride  # steady-zone K + V
        ) * 2  # fp16/bf16
        per_layer += self.batch_groups * 3 * self.n_centroids  # mask (bool) + cluster size (fp16/bf16)
        if self.no_offload:
            per_layer += self.batch_groups * (
                self.list_stride * self.head_dim * 4  # resident list K + V
                + (self.n_centroids + 1) * 4  # int32 cluster offsets, including the leading zero
                + self.buffer_size * 8  # source-page offsets and sizes (two int32s)
                + 12  # hit, miss and update counts (three int32s per group)
            )
        else:
            # five int32s per page and three int32 per group (hit/miss IDs and sizes, update slot).
            per_layer += self.batch_groups * (self.buffer_size*20 + 12)

        # Computation buffers shared by all layers on one GPU.
        per_device = self.batch_groups * (
            self.group_size * self.n_centroids * 4  # gemm_o (fp32)
            + self.group_size * ((self.n_centroids + 255) // 256) * 8  # norm + sum per tile (fp32)
            + self.n_centroids * 2  # dist (fp16/bf16)
            + self.max_compute_cluster_num * 10  # Top-K indices (int64) + values (fp16/bf16)
        ) + 4  # static_len_tensor (int32)
        per_device += self.batch_groups * self.group_size * self.head_dim * 2  # attn_out
        if self.use_cuda_graph:
            per_device += self.batch_groups * self.group_size * self.head_dim * 2  # query_buffer

        # Check each device independently against its actual free GPU memory.
        for device_idx in self.device_list:
            n_layers = sum(1 for ldx in range(self.layer_num) if self.layer_mapping[str(ldx)] == device_idx)
            device_bytes = (
                per_layer * n_layers + per_device
                + self.batch_groups * self.attention_splits[device_idx] * self.group_size * (self.head_dim + 4) * 4  # attention workspace
                + self.batch_groups * min(self.cache_size, self.buffer_size) * self.page_size * self.head_dim * 4  # admission staging buffer
            )
            free_gb = torch.cuda.mem_get_info(device_idx)[0] / 1024 / 1024 / 1024
            if free_gb - self.prefill_consumption <= (device_bytes / 1024 / 1024 / 1024) * 1.3:
                return False
        return True
    

    # --------------------------------------------------
    # Buffer management
    #---------------------------------------------------

    def allocate_computation_buffer(self):
        """Allocate layer-share buffers, dict for different GPUs"""
        # no buffer need to allocate if always dense full attention
        if not self.build_index_when_prefilling and not self.will_update_index:
            return

        self.gemm_o_dict, self.norm_dict, self.sum_dict, self.dist_dict = {}, {}, {}, {}
        self.cI_dict, self.cV_dict = {}, {}
        self.attention_workspace_dict = {}
        self.admission_keys_dict, self.admission_values_dict = {}, {}
        self.static_len_tensor_dict = {}
        self.attn_out_dict = {}
        if self.use_cuda_graph:
            self.query_buffer_dict = {}
        
        for device_idx in self.device_list:
            # for batch_gemm_softmax kernel
            self.gemm_o_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.group_size, self.n_centroids), device=device_idx, dtype=torch.float32
            ).contiguous()
            self.norm_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.group_size, (self.n_centroids+256-1)//256),
                device=device_idx, dtype=torch.float32
            ).contiguous()
            self.sum_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.group_size, (self.n_centroids+256-1)//256),
                device=device_idx, dtype=torch.float32
            ).contiguous()
            self.dist_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.n_centroids), device=device_idx, dtype=self.dtype
            ).contiguous()
            
            # for topk
            self.cI_dict[device_idx] = torch.zeros((self.batch_groups, self.max_compute_cluster_num),
                                                    device=device_idx, dtype=torch.int64).contiguous()
            self.cV_dict[device_idx] = torch.zeros((self.batch_groups, self.max_compute_cluster_num),
                                                    device=device_idx, dtype=self.dtype).contiguous()
            
            # whether need to store admission keys and values
            admission_pages = 0 if self.attention_splits[device_idx] == 1 and self.group_size <= 8 else min(self.cache_size, self.buffer_size)
            self.admission_keys_dict[device_idx] = torch.zeros(
                (self.batch_groups, admission_pages, self.page_size, self.head_dim), 
                dtype=self.dtype, device=device_idx
            ).contiguous()
            self.admission_values_dict[device_idx] = torch.zeros(
                (self.batch_groups, admission_pages, self.page_size, self.head_dim), 
                dtype=self.dtype, device=device_idx
            ).contiguous()
            self.attention_workspace_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.attention_splits[device_idx], self.group_size, self.head_dim+4),
                dtype=torch.float32, device=device_idx
            ).contiguous()
            self.static_len_tensor_dict[device_idx] = torch.tensor(self.static_pattern_total, dtype=torch.int32, device=device_idx)
            self.attn_out_dict[device_idx] = torch.zeros(
                (self.batch_size, 1, self.num_heads, self.head_dim), dtype=self.dtype, device=device_idx
            ).contiguous()
            
            # allocate buffers used when enable CUDA graphs
            if self.use_cuda_graph:
                self.query_buffer_dict[device_idx] = torch.zeros(
                    (self.batch_groups, 1, self.group_size, self.head_dim), dtype=self.dtype, device=device_idx
                ).contiguous()
        
        if not self.no_offload:
            for ldx in range(self.layer_num):
                self.wave_buffer[ldx].set_indices(
                    self.hit_unit_idices[ldx], self.hit_unit_sizes[ldx], None, self.hit_num_units[ldx],
                    self.miss_unit_idices[ldx], self.miss_unit_sizes[ldx], None, self.miss_num_units[ldx],
                    None, None, self.update_cache_indices[ldx], self.update_num_units[ldx],
                    self.cI_dict[self.layer_mapping[str(ldx)]][..., :self.nprobe]
                )

        # point to the buffer of current layer's device
        self.cI = self.cI_dict[self.layer_mapping[str(0)]]
        self.static_len_tensor = self.static_len_tensor_dict[self.layer_mapping[str(0)]]
        self.gemm_o = self.gemm_o_dict[self.layer_mapping[str(0)]]
        self.norm = self.norm_dict[self.layer_mapping[str(0)]]
        self.sum = self.sum_dict[self.layer_mapping[str(0)]]
        self.dist = self.dist_dict[self.layer_mapping[str(0)]]
        self.cV = self.cV_dict[self.layer_mapping[str(0)]]
        self.attention_workspace = self.attention_workspace_dict[self.layer_mapping[str(0)]]
        self.admission_keys = self.admission_keys_dict[self.layer_mapping[str(0)]]
        self.admission_values = self.admission_values_dict[self.layer_mapping[str(0)]]
        self.attn_out = self.attn_out_dict[self.layer_mapping[str(0)]]
        if self.use_cuda_graph:
            self.query_buffer = self.query_buffer_dict[self.layer_mapping[str(0)]]

    def prepare_cache(self):
        """Ensure GPU cache and buffers are allocated before decoding"""
        if self.build_index_when_prefilling:
            # sync the last batch of the last layer
            if self.wave_buffer is not None:
                self.wave_buffer[self.layer_num-1].construction_sync()
                self.clusters_cpu, self.cluster_size_cpu = None, None
                self.offload_keys, self.offload_values = None, None
            # clear temp memory
            self.temp_keys, self.temp_values = None, None
            torch.cuda.empty_cache()

        # clear wave buffer and thread pool if not using offloading
        if self.no_offload:
            self.wave_buffer = None
            self.thread_pool = None

        if not self.allocated:  # allocate GPU cache and buffers after prefilling
            self.cache_keys, self.cache_values = [], []
            for ldx in range(self.layer_num):
                layer_device = self.layer_mapping[str(ldx)]
                self.cache_keys.append(
                    torch.zeros((self.batch_size, self.kv_head, self.cache_size, self.page_size, self.head_dim),
                                dtype=self.dtype, device=layer_device).contiguous()
                )
                self.cache_values.append(
                    torch.zeros((self.batch_size, self.kv_head, self.cache_size, self.page_size, self.head_dim),
                                dtype=self.dtype, device=layer_device).contiguous()
                )
                # Enqueue all pinned H2D copies first so multi-GPU transfers overlap across devices.
                if self.no_offload:
                    self.list_keys[ldx] = self.list_keys[ldx].to(layer_device, non_blocking=True)
                    self.list_values[ldx] = self.list_values[ldx].to(layer_device, non_blocking=True)
                self.centroids[ldx] = self.centroids[ldx].to(layer_device, non_blocking=True)
                self.value_sum[ldx] = self.value_sum[ldx].to(layer_device, non_blocking=True)
                self.cluster_sigma[ldx] = self.cluster_sigma[ldx].to(layer_device, non_blocking=True)
            # Then move the remaining meta index to their respective devices
            for ldx in range(self.layer_num):
                layer_device = self.layer_mapping[str(ldx)]
                if self.no_offload:
                    self.cluster_size_cumsum[ldx] = self.cluster_size_cumsum[ldx].to(layer_device)
                self.centroids_mask[ldx] = self.centroids_mask[ldx].to(layer_device)
                self.cluster_size[ldx] = self.cluster_size[ldx].to(layer_device)
            # Synchronize before releasing pinned pools so async H2D DMA finishes before cudaHostUnregister/munmap.
            for device_idx in self.device_list:
                torch.cuda.synchronize(device_idx)
            self._meta_index_pools = []
            if self.no_offload:
                self._kv_pools = []
            self.allocate_computation_buffer()
    

    # --------------------------------------------------
    # Prefilling
    #---------------------------------------------------

    def prefill_update_kv_cache(self, query_states, key_states, value_states, layer_idx, start_bdx): 
        """
        Update the key & value cache per layer during prefilling.
        Args:
            query_states: [bsz, seq_len, head_num, head_dim]
            key_states: [bsz, seq_len, group_num, head_dim]
            value_states: [bsz, seq_len, group_num, head_dim]
            layer_idx: layer index
            start_bdx: start batch index
        """    
        bsz, seq_len, group_num, head_dim = key_states.shape
        assert bsz <= self.prefill_bsz, f"Prefilling batch size ({bsz}) should <= {self.prefill_bsz}."
        assert seq_len <= self.input_length, f"seq_len({seq_len}) should <= input_length({self.input_length})"
        # assert group_num == self.kv_head, f"kv_head({self.kv_head}) should equal to group_num({group_num})"
        # assert head_dim == self.head_dim, f"head_dim({head_dim}) should equal to self.head_dim({self.head_dim})"

        # start index for valid sequence in the current batch
        valid_start = self.valid_start_list[start_bdx]
        
        if self.build_index_when_prefilling:
            # sync for the previous layer and batch finish their page organization
            if self.wave_buffer is not None:
                if layer_idx > 0:
                    self.wave_buffer[layer_idx-1].construction_sync()
                elif start_bdx > 0: # layer_idx == 0
                    self.wave_buffer[self.layer_num-1].construction_sync()
            
            # store in `self` to avoid deleting when async offload to CPU, shape: (bsz*group_num, seq_len, dim)
            self.temp_keys = key_states[:, valid_start+self.static_pattern_start:seq_len-self.static_pattern_end, :, :].transpose(1, 2).reshape(bsz*self.kv_head, -1, self.head_dim).contiguous()
            self.temp_values = value_states[:, valid_start+self.static_pattern_start:seq_len-self.static_pattern_end, :, :].transpose(1, 2).reshape(bsz*self.kv_head, -1, self.head_dim).contiguous()
            if self.wave_buffer is not None:
                self.mainevents[self.layer_mapping[str(layer_idx)]].record()
                # async offload keys & values to CPU
                valid_length = seq_len - self.static_pattern_total - valid_start
                layer_device = self.layer_mapping[str(layer_idx)]
                with torch.cuda.stream(self.copystreams[layer_device]):
                    self.mainevents[layer_device].wait()
                    if valid_length == self.offload_keys.shape[1]:
                        self.offload_keys[:bsz*self.kv_head, :, :].copy_(self.temp_keys, non_blocking=True)
                        self.offload_values[:bsz*self.kv_head, :, :].copy_(self.temp_values, non_blocking=True)
                    else:   # loop to preserve pinned for fast copy
                        for i in range(bsz*self.kv_head):
                            self.offload_keys[i, :valid_length, :].copy_(self.temp_keys[i], non_blocking=True)
                            self.offload_values[i, :valid_length, :].copy_(self.temp_values[i], non_blocking=True)
                    self.copyevents[layer_device].record()
            
            # copy steady zone KV
            end_bdx = start_bdx + bsz
            self.steady_zone_keys[layer_idx][start_bdx:end_bdx, :, :self.static_pattern_start, :] = \
                key_states[:, valid_start:valid_start+self.static_pattern_start, :, :].transpose(1, 2)
            self.steady_zone_keys[layer_idx][start_bdx:end_bdx, :, self.static_pattern_start:self.static_pattern_total, :] = \
                key_states[:, seq_len-self.static_pattern_end:seq_len, :, :].transpose(1, 2)
            self.steady_zone_values[layer_idx][start_bdx:end_bdx, :, :self.static_pattern_start, :] = \
                value_states[:, valid_start:valid_start+self.static_pattern_start, :, :].transpose(1, 2)
            self.steady_zone_values[layer_idx][start_bdx:end_bdx, :, self.static_pattern_start:self.static_pattern_total, :] = \
                value_states[:, seq_len-self.static_pattern_end:seq_len, :, :].transpose(1, 2)

            # compute key mean, shape (bsz*group_num, 1, head_dim)
            mean_key = torch.mean(self.temp_keys, dim=1, keepdim=True)

            # segmented clustering
            _centroids, _value_sum, _clusters, _cluster_size, sigma_squareds = segment_k_means(
                key=self.temp_keys-mean_key,    # centering to 0
                value=self.temp_values,
                num_centroids=self.n_centroids,
                num_segments=self.n_segment,
                compute_sigma=True,
            )
            _centroids += mean_key
            # assert _centroids.shape[-2] == _value_sum.shape[-2] == _cluster_size.shape[-1] == _clusters.shape[-2] == sigma_squareds.shape[-2] == self.n_centroids

            # copy meta index
            self.centroids[layer_idx][start_bdx*self.kv_head:end_bdx*self.kv_head, :, :].copy_(_centroids)  # (bsz*group_num, n_centroids, dim)
            self.value_sum[layer_idx][start_bdx*self.kv_head:end_bdx*self.kv_head, :, :].copy_(_value_sum)  # (bsz*group_num, n_centroids, dim)
            self.centroids_mask[layer_idx][start_bdx*self.kv_head:end_bdx*self.kv_head, :].copy_(_cluster_size == 0)  # (bsz*group_num, n_centroids)
            self.cluster_size[layer_idx][start_bdx*self.kv_head:end_bdx*self.kv_head, :].copy_(_cluster_size.to(self.dtype))  # (bsz*group_num, n_centroids)
            self.cluster_sigma[layer_idx][start_bdx*self.kv_head:end_bdx*self.kv_head, :, :].copy_(sigma_squareds)  # (bsz*group_num, n_centroids, dim)
            if self.no_offload:
                self.cluster_size_cumsum[layer_idx][start_bdx*self.kv_head:end_bdx*self.kv_head, 1:].copy_(
                    _cluster_size.cumsum(dim=-1, dtype=torch.int32)
                )
            
            if self.wave_buffer is not None:  # prepare cluster info for CPU organize
                self.cluster_size_cpu = _cluster_size.cpu().contiguous()  # (bsz*group_num, n_centroids)
                self.clusters_cpu = _clusters.cpu().contiguous()          # (bsz*group_num, n_centroids, max_cluster_size)
            else:  # GPU organize
                reorganize_vectors(
                    self.temp_keys, self.list_keys[layer_idx][start_bdx:end_bdx],
                    self.temp_values, self.list_values[layer_idx][start_bdx:end_bdx],
                    _clusters, self.cluster_size_cumsum[layer_idx][start_bdx*self.kv_head:end_bdx*self.kv_head],
                    bsz*self.kv_head, 1
                )
        else:   # do not build index during prefilling, KV are all on GPU
            assert valid_start == 0, f"Requests in the same batch should have the same length."
            end_bdx = start_bdx + bsz
            # Copy and append KV to GPU buffer
            if self.no_offload and self.will_update_index:
                keys, values = self.list_keys[layer_idx], self.list_values[layer_idx]
            else:
                keys, values = self.steady_zone_keys[layer_idx], self.steady_zone_values[layer_idx]
            keys[start_bdx:end_bdx, :, :seq_len, :].copy_(key_states.transpose(1, 2))
            values[start_bdx:end_bdx, :, :seq_len, :].copy_(value_states.transpose(1, 2))
            
        if (layer_idx == self.layer_num - 1) and (start_bdx + bsz == self.batch_size):
            self.context += seq_len

            if self.build_index_when_prefilling:
                self.index_built = True
                if self.use_cuda_graph:
                    self.attn_func = self.sparse_attention_with_cudagraph
                else:
                    self.attn_func = self.sparse_attention_func
            else:
                self.static_pattern_total = seq_len

        return key_states[:, valid_start:, :, :], value_states[:, valid_start:, :, :]   # ignore mask tokens, shape: (bsz, seq_len, kv_head, dim)

    def sync(self, layer_idx, start_bdx):  
        """Wait async offloading on copystream -> organize KV on wave buffer"""
        if self.build_index_when_prefilling and self.wave_buffer is not None:
            # wait for offload finish
            self.copyevents[self.layer_mapping[str(layer_idx)]].synchronize()
            # async organize kv
            self.wave_buffer[layer_idx].async_construction(
                self.clusters_cpu,      # (bsz*group_num, n_centroids, max_cluster_size)
                self.cluster_size_cpu,  # (bsz*group_num, n_centroids)
                start_bdx
            )


    def _update_kv_cache(self):
        """Update KV cache when length exceed THRESHOLD"""
        if self.index_built:
            segment_size = self.UPDATE_SEGMENT
            new_n_centroids = self.UPDATE_CENTROIDS
            self.nprobe += self.UPDATE_NPROBE
            next_compute_count = self.max_compute_cluster_num + self.UPDATE_NPROBE + self.UPDATE_ES
            if not self.no_offload:
                offload_keys, offload_values = self.offload_update_keys, self.offload_update_values
        else:
            segment_size = self.BUILD_SEGMENT
            new_n_centroids = self.BUILD_CENTROIDS
            self.nprobe += self.BUILD_NPROBE
            next_compute_count = self.max_compute_cluster_num + self.BUILD_NPROBE + self.BUILD_ES
            if not self.no_offload:
                offload_keys, offload_values = self.offload_build_keys, self.offload_build_values

        # Allocate TopK buffers
        for device_idx in self.device_list:
            self.cI_dict[device_idx] = torch.zeros(
                (self.batch_groups, next_compute_count), device=device_idx, dtype=torch.int64
            ).contiguous()
            self.cV_dict[device_idx] = torch.zeros(
                (self.batch_groups, next_compute_count), device=device_idx, dtype=self.dtype
            ).contiguous()

        for ldx in range(self.layer_num):
            layer_device = self.layer_mapping[str(ldx)]
            torch.cuda.set_device(layer_device)
            
            # build first index and all KV in GPU
            if not self.index_built and self.no_offload:
                keys, values = self.list_keys[ldx], self.list_values[ldx]
                # move sink window into the steady zone
                self.steady_zone_keys[ldx][:, :, :self.static_pattern_start, :] = keys[:, :, :self.static_pattern_start, :]
                self.steady_zone_values[ldx][:, :, :self.static_pattern_start, :] = values[:, :, :self.static_pattern_start, :]
            else:
                keys, values = self.steady_zone_keys[ldx], self.steady_zone_values[ldx]
            
            # Extract update segment from the steady zone, (batch_groups, segment_size, head_dim)
            update_keys = keys[:, :, self.static_pattern_start:self.static_pattern_total-self.static_pattern_end, :].clone().reshape(self.batch_groups, segment_size, self.head_dim).contiguous()
            update_values = values[:, :, self.static_pattern_start:self.static_pattern_total-self.static_pattern_end, :].clone().reshape(self.batch_groups, segment_size, self.head_dim).contiguous()
            
            if not self.no_offload:
                self.mainevents[layer_device].record()

            # move local window
            self.steady_zone_keys[ldx][:, :, self.static_pattern_start:self.static_pattern_start+self.static_pattern_end, :] = \
                keys[:, :, self.static_pattern_total-self.static_pattern_end:self.static_pattern_total, :]
            self.steady_zone_values[ldx][:, :, self.static_pattern_start:self.static_pattern_start+self.static_pattern_end, :] = \
                values[:, :, self.static_pattern_total-self.static_pattern_end:self.static_pattern_total, :]

            # async offload
            if not self.no_offload:
                with torch.cuda.stream(self.copystreams[layer_device]):
                    self.mainevents[layer_device].wait()
                    offload_keys.copy_(update_keys, non_blocking=True)
                    offload_values.copy_(update_values, non_blocking=True)
                    self.copyevents[layer_device].record()
            
            # compute key mean, shape (batch_groups, 1, head_dim)
            mean_key = torch.mean(update_keys, dim=1, keepdim=True)
            
            # segmented clustering
            _centroids, _value_sum, _clusters, _cluster_size, sigma_squareds = segment_k_means(
                key=update_keys-mean_key,   # centering to 0, (batch_groups, segment_size, head_dim)
                value=update_values,        # (batch_groups, segment_size, head_dim)
                num_centroids=new_n_centroids,
                num_segments=1,
                compute_sigma=True,
            )
            _centroids += mean_key
            # assert _centroids.shape[-2] == _value_sum.shape[-2] == _cluster_size.shape[-1] == _clusters.shape[-2] == sigma_squareds.shape[-2] == new_n_centroids

            # append to meta index
            self.centroids[ldx] = torch.cat((self.centroids[ldx], _centroids), dim=1)  # (batch_groups, new_n_centroids, dim)
            self.value_sum[ldx] = torch.cat((self.value_sum[ldx], _value_sum), dim=1)  # (batch_groups, new_n_centroids, dim)
            self.centroids_mask[ldx] = torch.cat((self.centroids_mask[ldx], _cluster_size == 0), dim=1) # (batch_groups, new_n_centroids)
            self.cluster_size[ldx] = torch.cat((self.cluster_size[ldx], _cluster_size.to(self.dtype)), dim=1) # (batch_groups, new_n_centroids)
            self.cluster_sigma[ldx] = torch.cat((self.cluster_sigma[ldx], sigma_squareds), dim=1) # (batch_groups, new_n_centroids, dim)
            # assert self.centroids[ldx].shape[-2] == self.value_sum[ldx].shape[-2] == self.centroids_mask[ldx].shape[-1] == self.cluster_size[ldx].shape[-1] == self.cluster_sigma[ldx].shape[-2] == self.n_centroids + new_n_centroids

            if self.no_offload:
                prefix = torch.cat((self.cluster_size_cumsum[ldx][:, -1:], _cluster_size), dim=-1).cumsum(dim=-1, dtype=torch.int32)
                reorganize_vectors(update_keys, self.list_keys[ldx], update_values, self.list_values[ldx],
                                   _clusters, prefix, self.batch_groups, 1)
                self.cluster_size_cumsum[ldx] = torch.cat((self.cluster_size_cumsum[ldx], prefix[:, 1:]), dim=-1)
            else:
                # update wave buffer
                self.copyevents[layer_device].synchronize()
                self.wave_buffer[ldx].update_kv(
                    offload_keys,                       # (batch_groups, segment_size, head_dim)
                    offload_values,                     # (batch_groups, segment_size, head_dim)
                    _clusters.cpu().contiguous(),       # (batch_groups, new_n_centroids, max_cluster_size)
                    _cluster_size.cpu().contiguous(),   # (batch_groups, new_n_centroids)
                    self.cI_dict[layer_device][..., :self.nprobe]  # (batch_groups, new_nprobe)
                )
        
        # reset current device (layer 0)
        torch.cuda.set_device(self.layer_mapping[str(0)])
        # Index growth resizes the Top-K and clustering buffers, so a captured graph cannot be reused.
        assert not self.use_cuda_graph, "CUDA Graph does not support index updating."
        if not self.index_built:
            if not self.no_offload: # clear offload build buffers
                self.offload_build_keys, self.offload_build_values = None, None
            self.n_centroids += self.BUILD_CENTROIDS
            self.es_cluster_num += self.BUILD_ES
            # Switch from dense to sparse
            self.index_built = True
            self.THRESHOLD = self.static_pattern_start + self.static_pattern_end + self.UPDATE_SEGMENT
            self.attn_func = self.sparse_attention_func
        else:
            self.n_centroids += self.UPDATE_CENTROIDS
            self.es_cluster_num += self.UPDATE_ES
        self.max_compute_cluster_num = next_compute_count
        
        # re-allocate layer-share buffers
        for device_idx in self.device_list:
            self.gemm_o_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.group_size, self.n_centroids), device=device_idx, dtype=torch.float32
            ).contiguous()
            self.norm_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.group_size, (self.n_centroids+256-1)//256), 
                device=device_idx, dtype=torch.float32
            ).contiguous()
            self.sum_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.group_size, (self.n_centroids+256-1)//256),
                device=device_idx, dtype=torch.float32
            ).contiguous()
            self.dist_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.n_centroids), device=device_idx, dtype=self.dtype
            ).contiguous()
        
        # set pointers to current device (layer 0)
        self.gemm_o = self.gemm_o_dict[self.layer_mapping[str(0)]]
        self.norm = self.norm_dict[self.layer_mapping[str(0)]]
        self.sum = self.sum_dict[self.layer_mapping[str(0)]]
        self.dist = self.dist_dict[self.layer_mapping[str(0)]]
        self.cI = self.cI_dict[self.layer_mapping[str(0)]]
        self.cV = self.cV_dict[self.layer_mapping[str(0)]]
        self.static_len_tensor = self.static_len_tensor_dict[self.layer_mapping[str(0)]]
        self.attention_workspace = self.attention_workspace_dict[self.layer_mapping[str(0)]]
        self.admission_keys = self.admission_keys_dict[self.layer_mapping[str(0)]]
        self.admission_values = self.admission_values_dict[self.layer_mapping[str(0)]]
        self.attn_out = self.attn_out_dict[self.layer_mapping[str(0)]]
        
        # reset static zone length
        self.static_pattern_total = self.static_pattern_start + self.static_pattern_end

        print(f"nprobe: {self.nprobe}, es_cluster_num: {self.es_cluster_num}, max_compute_cluster_num: {self.max_compute_cluster_num}, n_centroids: {self.n_centroids}")


    def decode_update_kv_cache(
        self,
        key_states,         # (bsz, seq_len(=1), group_num, dim)
        value_states,       # (bsz, seq_len(=1), group_num, dim)
        layer_idx
    ):
        # Build or update the index before appending past the current segment.
        if self.will_update_index and self.static_pattern_total == self.THRESHOLD:
            self._update_kv_cache()

        # Append to the steady zone buffer
        if self.no_offload and self.will_update_index and not self.index_built:
            keys, values = self.list_keys[layer_idx], self.list_values[layer_idx]
        else:
            keys, values = self.steady_zone_keys[layer_idx], self.steady_zone_values[layer_idx]
        keys[:, :, self.static_pattern_total, :] = key_states[:, 0, :, :]
        values[:, :, self.static_pattern_total, :] = value_states[:, 0, :, :]

        if layer_idx == self.layer_num - 1:
            self.context += 1
            self.static_pattern_total += 1

        return None, None   # not use the return value


    # --------------------------------------------------
    # Decoding attention
    #---------------------------------------------------

    def dense_attention(self, queries, layer_idx, static_len):
        """
        Full Attention
        Args:
            queries: query vector, shape: (batch_size, 1, head_num, dim), gpu torch tensor
            layer_idx: layer index
            static_len: valid length of the dense KV prefix
        """
        self.valid_lengths.fill_(static_len)
        if self.no_offload and self.will_update_index:
            keys, values = self.list_keys[layer_idx], self.list_values[layer_idx]
        else:
            keys, values = self.steady_zone_keys[layer_idx], self.steady_zone_values[layer_idx]
        attn_out = flash_attn_with_kvcache(
                queries.view(self.batch_groups, 1, self.group_size, self.head_dim), 
                keys.view(self.batch_groups, -1, 1, self.head_dim),
                values.view(self.batch_groups, -1, 1, self.head_dim),
                cache_seqlens=self.valid_lengths
            )
        return attn_out.view(self.batch_size, 1, self.num_heads, self.head_dim)
  
    def sparse_attention(self, queries, layer_idx, static_len):
        """
        Sparse Attention (offloading version)
        Args:
            queries: query vector, shape: (batch_size, 1, head_num, dim), gpu torch tensor
            layer_idx: layer index
            static_len: valid length of steady zone
        """
        if static_len is not None: # for cudagraph capture use
            self.static_len_tensor.fill_(static_len)
        q = queries.view(self.batch_groups, 1, self.group_size, self.head_dim)

        # 1. Softmax(QC^T) -> [batch_groups, group_size, n_centroids]
        # 2. Merge groups -> [batch_groups, n_centroids]
        # 3. Mask empty clusters
        batch_gemm_softmax(q, self.centroids[layer_idx], self.gemm_o, self.norm, self.sum,
                           self.dist, self.centroids_mask[layer_idx],
                           self.batch_groups, self.group_size, self.n_centroids, self.head_dim,
                           self.RSQRT_DIM, self.DTYPE_MIN)  
        torch.topk(self.dist, self.max_compute_cluster_num, dim=-1, largest=True, sorted=True, 
                   out=(self.cV, self.cI))
        
        # access cache and submit cache update jobs to thread pool
        self.wave_buffer[layer_idx].batch_access()

        # fused sparse attention computation
        fused_sparse_attention(
            q, self.steady_zone_keys[layer_idx], self.steady_zone_values[layer_idx],
            self.list_keys[layer_idx], self.list_values[layer_idx],
            self.cache_keys[layer_idx], self.cache_values[layer_idx],
            self.gemm_o, self.value_sum[layer_idx], self.cluster_size[layer_idx], self.cluster_sigma[layer_idx], 
            self.cI, self.nprobe,
            self.hit_unit_idices[layer_idx], self.hit_unit_sizes[layer_idx], self.hit_num_units[layer_idx],
            self.miss_unit_idices[layer_idx], self.miss_unit_sizes[layer_idx], self.miss_num_units[layer_idx],
            self.update_cache_indices[layer_idx], self.update_num_units[layer_idx],
            self.static_len_tensor, self.admission_keys, self.admission_values, self.attention_workspace, self.attn_out
        )
        return self.attn_out

    def sparse_attention_gpu(self, queries, layer_idx, static_len):
        """
        Sparse Attention (fully-GPU version)
        Args:
            queries: query vector, shape: (batch_size, 1, head_num, dim), gpu torch tensor
            layer_idx: layer index
            static_len: valid length of steady zone
        """
        if static_len is not None: # for cudagraph capture use
            self.static_len_tensor.fill_(static_len)
        q = queries.view(self.batch_groups, 1, self.group_size, self.head_dim)

        # 1. Softmax(QC^T) -> [batch_groups, group_size, n_centroids]
        # 2. Merge groups -> [batch_groups, n_centroids]
        # 3. Mask empty clusters
        batch_gemm_softmax(q, self.centroids[layer_idx], self.gemm_o, self.norm, self.sum,
                           self.dist, self.centroids_mask[layer_idx],
                           self.batch_groups, self.group_size, self.n_centroids, self.head_dim,
                           self.RSQRT_DIM, self.DTYPE_MIN)
        torch.topk(self.dist, self.max_compute_cluster_num, dim=-1, largest=True, sorted=True, 
                   out=(self.cV, self.cI))
        
        # Transfer selected cluster IDs to page IDs
        select_cluster_pages(
            self.cI, self.cluster_size_cumsum[layer_idx], self.nprobe,
            self.miss_unit_idices[layer_idx], self.miss_unit_sizes[layer_idx], self.miss_num_units[layer_idx]
        )
        
        # fused sparse attention computation
        fused_sparse_attention(
            q, self.steady_zone_keys[layer_idx], self.steady_zone_values[layer_idx],
            self.list_keys[layer_idx], self.list_values[layer_idx],
            self.cache_keys[layer_idx], self.cache_values[layer_idx],
            self.gemm_o, self.value_sum[layer_idx], self.cluster_size[layer_idx], self.cluster_sigma[layer_idx], 
            self.cI, self.nprobe,
            self.hit_unit_idices[layer_idx], self.hit_unit_sizes[layer_idx], self.hit_num_units[layer_idx],
            self.miss_unit_idices[layer_idx], self.miss_unit_sizes[layer_idx], self.miss_num_units[layer_idx],
            self.update_cache_indices[layer_idx], self.update_num_units[layer_idx],
            self.static_len_tensor, self.admission_keys, self.admission_values, self.attention_workspace, self.attn_out
        )
        return self.attn_out

    def sparse_attention_with_cudagraph(self, queries, layer_idx, static_len):
        """
        Sparse Attention with CUDA graph
        Args:
            queries: query vector, shape: (batch_size, 1, head_num, dim), gpu torch tensor
            layer_idx: layer index
            static_len: valid length of steady zone
        """
        self.static_len_tensor.fill_(static_len)
        self.query_buffer.copy_(queries.view(self.batch_groups, 1, self.group_size, self.head_dim), non_blocking=True)
        self.cudagraphs[layer_idx].replay()
        return self.attn_out
    
    def capture_cuda_graph(self):
        """Capture a single CUDA Graph per layer covering the entire sparse attention pipeline."""
        if not self.use_cuda_graph:
            return
        
        print("Capture CUDA graphs")
        for layer_idx in range(self.layer_num):
            device = self.layer_mapping[str(layer_idx)]

            with torch.cuda.device(device):
                # Set the current device's tensors for CUDA graph capture
                self.gemm_o = self.gemm_o_dict[device]
                self.norm = self.norm_dict[device]
                self.sum = self.sum_dict[device]
                self.dist = self.dist_dict[device]
                self.cI = self.cI_dict[device]
                self.cV = self.cV_dict[device]
                self.static_len_tensor = self.static_len_tensor_dict[device]
                self.attention_workspace = self.attention_workspace_dict[device]
                self.admission_keys = self.admission_keys_dict[device]
                self.admission_values = self.admission_values_dict[device]
                self.attn_out = self.attn_out_dict[device]
                
                capture_stream = torch.cuda.Stream(device=device)
                torch.cuda.synchronize()

                with torch.cuda.graph(self.cudagraphs[layer_idx], stream=capture_stream):
                    self.sparse_attention_func(self.query_buffer_dict[device], layer_idx, None)
                
                torch.cuda.synchronize()

        # reset to the first device after capturing CUDA graphs
        self.gemm_o = self.gemm_o_dict[self.layer_mapping[str(0)]]
        self.norm = self.norm_dict[self.layer_mapping[str(0)]]
        self.sum = self.sum_dict[self.layer_mapping[str(0)]]
        self.dist = self.dist_dict[self.layer_mapping[str(0)]]
        self.cI = self.cI_dict[self.layer_mapping[str(0)]]
        self.cV = self.cV_dict[self.layer_mapping[str(0)]]
        self.static_len_tensor = self.static_len_tensor_dict[self.layer_mapping[str(0)]]
        self.attention_workspace = self.attention_workspace_dict[self.layer_mapping[str(0)]]
        self.admission_keys = self.admission_keys_dict[self.layer_mapping[str(0)]]
        self.admission_values = self.admission_values_dict[self.layer_mapping[str(0)]]
        self.attn_out = self.attn_out_dict[self.layer_mapping[str(0)]]