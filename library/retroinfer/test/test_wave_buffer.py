import math
import torch
from retroinfer_kernels import ThreadPool, WaveBufferGPU

dtype = torch.bfloat16

batch_size = 4
layer_num = 2
kv_head = 8
head_dim = 128
page_size = 8
pages_per_cluster = 2

prefill_bsz = 2     # no more than batch size
input_length = 32001
update_segment = 1024
list_stride = input_length + update_segment

n_centroids = input_length // (page_size * pages_per_cluster)
n_centroids_new = update_segment // (page_size * pages_per_cluster)
nprobe = round(n_centroids * 0.015)
nprobe_new = round(n_centroids_new * 0.015)
assert (nprobe > 0) and (nprobe_new > 0), "nprobe is zero, please set a larger input length"
print(n_centroids, n_centroids_new, nprobe, nprobe_new)

cache_size = (nprobe + nprobe_new) * 3 * pages_per_cluster
buffer_size = (nprobe + nprobe_new) * 4 * pages_per_cluster

thread_pool = ThreadPool(16)
thread_pool_pointer = thread_pool.get()

torch.cuda.set_device(0)
wave_buffer = [
    WaveBufferGPU(
        batch_size, kv_head, head_dim, nprobe, nprobe_new, page_size,
        n_centroids + n_centroids_new, buffer_size, cache_size, 16, thread_pool_pointer
    )
    for _ in range(layer_num)
]

hit_unit_idices = [torch.zeros((batch_size * kv_head, buffer_size), dtype=torch.int32, device="cuda:0").contiguous() for _ in range(layer_num)]
hit_unit_sizes = [torch.zeros((batch_size * kv_head, buffer_size), dtype=torch.int32, device="cuda:0").contiguous() for _ in range(layer_num)]
hit_unit_sizes_cumsum = [torch.zeros((batch_size * kv_head, buffer_size), dtype=torch.int32, device="cuda:0").contiguous() for _ in range(layer_num)]
hit_num_units = [torch.zeros((batch_size * kv_head), dtype=torch.int32, device="cuda:0").contiguous() for _ in range(layer_num)]

miss_unit_idices = [torch.zeros((batch_size * kv_head, buffer_size), dtype=torch.int32, device="cuda:0").contiguous() for _ in range(layer_num)]
miss_unit_sizes = [torch.zeros((batch_size * kv_head, buffer_size), dtype=torch.int32, device="cuda:0").contiguous() for _ in range(layer_num)]
miss_unit_sizes_cumsum = [torch.zeros((batch_size * kv_head, buffer_size), dtype=torch.int32, device="cuda:0").contiguous() for _ in range(layer_num)]
miss_num_units = [torch.zeros((batch_size * kv_head), dtype=torch.int32, device="cuda:0").contiguous() for _ in range(layer_num)]

update_buffer_indices = [torch.zeros((batch_size * kv_head, buffer_size), dtype=torch.int32, device="cuda:0").contiguous() for _ in range(layer_num)]
update_unit_sizes = [torch.zeros((batch_size * kv_head, buffer_size), dtype=torch.int32, device="cuda:0").contiguous() for _ in range(layer_num)]
update_cache_indices = [torch.zeros((batch_size * kv_head, buffer_size), dtype=torch.int32, device="cuda:0").contiguous() for _ in range(layer_num)]
update_num_units = [torch.zeros((batch_size * kv_head), dtype=torch.int32, device="cuda:0").contiguous() for _ in range(layer_num)]

cluster_ids = torch.empty((batch_size * kv_head, nprobe), dtype=torch.int64, device="cuda:0").contiguous()

for ldx in range(layer_num):
    wave_buffer[ldx].set_indices(
        hit_unit_idices[ldx], hit_unit_sizes[ldx], hit_unit_sizes_cumsum[ldx], hit_num_units[ldx],
        miss_unit_idices[ldx], miss_unit_sizes[ldx], miss_unit_sizes_cumsum[ldx], miss_num_units[ldx],
        update_buffer_indices[ldx], update_unit_sizes[ldx], update_cache_indices[ldx], update_num_units[ldx],
        cluster_ids
    )

offload_keys = torch.empty((prefill_bsz * kv_head, input_length, head_dim), dtype=dtype, pin_memory=True).contiguous()
offload_values = torch.empty((prefill_bsz * kv_head, input_length, head_dim), dtype=dtype, pin_memory=True).contiguous()

list_keys = []
list_values = []
for ldx in range(layer_num):
    list_keys.append(torch.empty((batch_size, kv_head, list_stride, head_dim), dtype=dtype, pin_memory=True).contiguous())
    list_values.append(torch.empty((batch_size, kv_head, list_stride, head_dim), dtype=dtype, pin_memory=True).contiguous())
    wave_buffer[ldx].set_kv(list_keys[ldx], list_values[ldx], offload_keys, offload_values)


def gen_clusters(a, x, bsz=1, begin_idx_list=None, random_length=False):
    if random_length:
        length_list = torch.randint(int(a * 0.9), a + 1, (bsz,), dtype=torch.int32)
    else:
        length_list = torch.tensor([a for _ in range(bsz)], dtype=torch.int32)

    cluster_sizes = torch.zeros((bsz, x), dtype=torch.int32)
    for i in range(bsz):
        cuts = torch.sort(torch.randint(1, length_list[i], (x - 1,), dtype=torch.int32)).values
        cuts = torch.cat([torch.tensor([0]), cuts, torch.tensor([length_list[i]])])
        temp = (cuts[1:] - cuts[:-1]).to(torch.int32)
        assert temp.sum().item() == length_list[i].item()
        cluster_sizes[i] = temp

    max_size = cluster_sizes.max().item()
    clusters = torch.zeros((bsz, x, max_size), dtype=torch.int32)
    cluster_block_list = [[] for _ in range(bsz)]
    final_idx_list = [0 for _ in range(bsz)]
    for i in range(bsz):
        indices = torch.randperm(length_list[i], dtype=torch.int32)
        start_idx = 0
        begin_idx = 0 if begin_idx_list is None else begin_idx_list[i]
        for j in range(x):
            clusters[i, j, :cluster_sizes[i, j]] = indices[start_idx:start_idx + cluster_sizes[i, j]]
            if cluster_sizes[i, j] == 0:
                cluster_block_list[i].append([])
            else:
                cluster_block_list[i].append(
                    [begin_idx + start_idx + page_size * k for k in range(math.ceil(cluster_sizes[i, j] / page_size))]
                )
            start_idx += cluster_sizes[i, j].item()
        final_idx_list[i] = start_idx + begin_idx

    return clusters, cluster_sizes, cluster_block_list, final_idx_list


print("Begin Prefill")
cluster_block_lists = [[] for _ in range(layer_num)]
final_idx_lists = [[] for _ in range(layer_num)]
for start_bdx in range(0, batch_size, prefill_bsz):
    bsz = min(prefill_bsz, batch_size - start_bdx)
    for ldx in range(layer_num):
        offload_keys[:bsz * kv_head] = torch.randn((bsz * kv_head, input_length, head_dim), dtype=dtype)
        offload_values[:bsz * kv_head] = torch.randn((bsz * kv_head, input_length, head_dim), dtype=dtype)
        clusters, cluster_sizes, temp_list, temp_final_idx = gen_clusters(
            input_length, n_centroids, bsz * kv_head, random_length=True
        )
        cluster_block_lists[ldx].extend(temp_list)
        final_idx_lists[ldx].extend(temp_final_idx)
        wave_buffer[ldx].async_construction(clusters, cluster_sizes, start_bdx)
        wave_buffer[ldx].construction_sync()
for ldx in range(layer_num):
    assert len(cluster_block_lists[ldx]) == batch_size * kv_head
    assert len(final_idx_lists[ldx]) == batch_size * kv_head
print("Prefill Done")


def search():
    for _ in range(10):
        for ldx in range(layer_num):
            for bdx in range(batch_size * kv_head):
                candidates = torch.randperm(n_centroids)
                idx = 0
                for cid in candidates:
                    if len(cluster_block_lists[ldx][bdx][cid]) > 0:
                        cluster_ids[bdx][idx] = cid
                        idx += 1
                    if idx == nprobe:
                        break
            wave_buffer[ldx].batch_access()
            wave_buffer[ldx].sync()
            torch.cuda.synchronize()
            for bdx in range(batch_size * kv_head):
                ground_truth_blocks = set()
                for cid in cluster_ids[bdx]:
                    ground_truth_blocks.update(cluster_block_lists[ldx][bdx][cid])
                assert hit_num_units[ldx][bdx].item() + miss_num_units[ldx][bdx].item() == len(ground_truth_blocks)
                for miss in miss_unit_idices[ldx][bdx][:miss_num_units[ldx][bdx]]:
                    assert miss.item() in ground_truth_blocks
                for sizes, offsets, counts in (
                    (hit_unit_sizes, hit_unit_sizes_cumsum, hit_num_units),
                    (miss_unit_sizes, miss_unit_sizes_cumsum, miss_num_units),
                ):
                    count = counts[ldx][bdx].item()
                    valid_sizes = sizes[ldx][bdx, :count]
                    expected = valid_sizes.cumsum(0, dtype=torch.int32) - valid_sizes
                    assert torch.equal(offsets[ldx][bdx, :count], expected)
                count = update_num_units[ldx][bdx].item()
                assert torch.equal(update_unit_sizes[ldx][bdx, :count], miss_unit_sizes[ldx][bdx, :count])
                assert torch.equal(update_buffer_indices[ldx][bdx, :count], miss_unit_sizes_cumsum[ldx][bdx, :count])


print("Begin First Search")
search()
print("First Search Done")

print("Begin Update")
nprobe = nprobe + nprobe_new
cluster_ids = torch.empty((batch_size * kv_head, nprobe), dtype=torch.int64, device="cuda:0").contiguous()
for ldx in range(layer_num):
    update_keys = torch.randn((batch_size * kv_head, update_segment, head_dim), dtype=dtype)
    update_values = torch.randn((batch_size * kv_head, update_segment, head_dim), dtype=dtype)
    clusters, cluster_sizes, temp_list, final_idx_lists[ldx] = gen_clusters(
        update_segment, n_centroids_new, batch_size * kv_head, final_idx_lists[ldx]
    )
    for bdx in range(batch_size * kv_head):
        cluster_block_lists[ldx][bdx].extend(temp_list[bdx])
    wave_buffer[ldx].update_kv(update_keys, update_values, clusters, cluster_sizes, cluster_ids)
n_centroids += n_centroids_new
print("Update Done")

print("Begin Second Search")
search()
print("Second Search Done")
print("Pass")
