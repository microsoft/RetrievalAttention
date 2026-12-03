import time
import torch
from retroinfer_kernels import reorganize_vectors, select_cluster_pages


DTYPE = torch.bfloat16


def test_reorganize_vectors():
    """Verify reorganize_vectors against PyTorch indexing on random cluster partitions."""
    groups = 8
    dst_vector_num = 102790
    n_centroids = 3511
    dim = 128
    copy_cluster_num = 511
    copy_start = torch.randint(0, n_centroids - copy_cluster_num + 1, (1,), dtype=torch.int32)[0].item()

    # Randomly partition dst_vector_num tokens across n_centroids clusters per group
    cluster_sizes = torch.empty((groups, n_centroids), dtype=torch.int32, device='cuda')
    for i in range(groups):
        cuts = torch.sort(torch.randint(0, dst_vector_num, (n_centroids - 1,), dtype=torch.int32)).values
        cuts = torch.cat([torch.tensor([0]), cuts, torch.tensor([dst_vector_num])])
        cluster_sizes[i] = (cuts[1:] - cuts[:-1]).to(dtype=torch.int32, device='cuda')

    cluster_cumsum = torch.cumsum(cluster_sizes, dim=1, dtype=torch.int32)
    assert (cluster_cumsum[:, -1] == dst_vector_num).all(), f"{cluster_cumsum[:, -1]} != {dst_vector_num}"
    cluster_start_indices = cluster_cumsum - cluster_sizes

    max_cluster_size = 0
    src_vector_num = 0
    for i in range(groups):
        src_vector_num_group = 0
        for j in range(copy_cluster_num):
            max_cluster_size = max(max_cluster_size, cluster_sizes[i, copy_start + j].item())
            src_vector_num_group += cluster_sizes[i, copy_start + j].item()
        src_vector_num = max(src_vector_num, src_vector_num_group)

    key_src = torch.randn((groups, src_vector_num, dim), device='cuda', dtype=DTYPE).contiguous()
    key_dst1 = torch.randn((groups, dst_vector_num, dim), device='cuda', dtype=DTYPE).contiguous()
    key_dst2 = key_dst1.clone()

    value_src = torch.randn((groups, src_vector_num, dim), device='cuda', dtype=DTYPE).contiguous()
    value_dst1 = torch.randn((groups, dst_vector_num, dim), device='cuda', dtype=DTYPE).contiguous()
    value_dst2 = value_dst1.clone()

    clusters = torch.randint(-100, 2 * src_vector_num, (groups, copy_cluster_num, max_cluster_size), dtype=torch.int32, device='cuda')
    for i in range(groups):
        random_indices = torch.randperm(src_vector_num, dtype=torch.int32, device='cuda')
        start_idx = 0
        for j in range(copy_cluster_num):
            cluster_size = cluster_sizes[i, copy_start + j].item()
            clusters[i, j, :cluster_size] = random_indices[start_idx:start_idx + cluster_size]
            start_idx += cluster_size

    torch.cuda.synchronize()
    start = time.time()
    reorganize_vectors(key_src, key_dst1, value_src, value_dst1, clusters, cluster_cumsum, groups, copy_start)
    torch.cuda.synchronize()
    print("cuda time: ", time.time() - start)

    torch.cuda.synchronize()
    start = time.time()
    for i in range(groups):
        for j in range(copy_cluster_num):
            copy_cluster_size = cluster_sizes[i, copy_start + j].item()
            copy_start_index = cluster_start_indices[i, copy_start + j].item()
            copy_indices = clusters[i, j, :copy_cluster_size].long()
            key_dst2[i, copy_start_index:copy_start_index + copy_cluster_size, :] = key_src[i, copy_indices, :]
            value_dst2[i, copy_start_index:copy_start_index + copy_cluster_size, :] = value_src[i, copy_indices, :]
    torch.cuda.synchronize()
    print("torch time: ", time.time() - start)

    assert (key_dst1 == key_dst2).all()
    assert (value_dst1 == value_dst2).all()


def test_reorganize_large_index():
    """Verify reorganize_vectors on large cluster counts, large cluster sizes, and empty clusters."""
    groups = 2
    dim = 128
    copy_start = 1
    dst_start = 11

    for copy_cluster_num, max_cluster_size, src_vector_num in (
        (3, 512, 520), (3, 513, 521),
        (8193, 257, 289), (97, 2049, 2081),
        (3, 8193, 8200), (257, 16387, 16411),
    ):
        n_centroids = copy_cluster_num + copy_start
        cluster_sizes = torch.ones((groups, n_centroids), dtype=torch.int32, device='cuda').contiguous()
        cluster_sizes[:, 0] = dst_start
        cluster_sizes[:, copy_start + 1] = 0
        cluster_sizes[:, -1] = max_cluster_size
        cluster_sizes[1, copy_start] = 0
        cluster_cumsum = torch.cumsum(cluster_sizes, dim=1, dtype=torch.int32)
        cluster_start_indices = cluster_cumsum - cluster_sizes
        dst_vector_num = cluster_cumsum.max().item() + 3

        key_src = torch.randn((groups, src_vector_num, dim), device='cuda', dtype=DTYPE).contiguous()
        key_dst1 = torch.full((groups, dst_vector_num, dim), -7, device='cuda', dtype=DTYPE).contiguous()
        key_dst2 = key_dst1.clone()

        value_src = torch.randn((groups, src_vector_num, dim), device='cuda', dtype=DTYPE).contiguous()
        value_dst1 = torch.full((groups, dst_vector_num, dim), -7, device='cuda', dtype=DTYPE).contiguous()
        value_dst2 = value_dst1.clone()

        clusters = torch.empty((groups, copy_cluster_num, max_cluster_size), dtype=torch.int32, device='cuda').contiguous()
        for i in range(groups):
            copy_vector_num = cluster_sizes[i, copy_start:].sum().item()
            random_indices = torch.randint(src_vector_num, (copy_vector_num,), dtype=torch.int32, device='cuda')
            start_idx = 0
            for j in range(copy_cluster_num):
                cluster_size = cluster_sizes[i, copy_start + j].item()
                clusters[i, j, :cluster_size] = random_indices[start_idx:start_idx + cluster_size]
                start_idx += cluster_size

        reorganize_vectors(key_src, key_dst1, value_src, value_dst1, clusters, cluster_cumsum, groups, copy_start)
        torch.cuda.synchronize()

        for i in range(groups):
            for j in range(copy_cluster_num):
                copy_cluster_size = cluster_sizes[i, copy_start + j].item()
                copy_start_index = cluster_start_indices[i, copy_start + j].item()
                copy_indices = clusters[i, j, :copy_cluster_size].long()
                key_dst2[i, copy_start_index:copy_start_index + copy_cluster_size, :] = key_src[i, copy_indices, :]
                value_dst2[i, copy_start_index:copy_start_index + copy_cluster_size, :] = value_src[i, copy_indices, :]

        assert (key_dst1 == key_dst2).all()
        assert (value_dst1 == value_dst2).all()


def test_resident_page_selection():
    """Verify select_cluster_pages under CUDA Graph replay and zero-nprobe edge case."""
    groups = 2
    n_centroids = 6
    nprobe = 2
    index_size = 5
    index_start = 1
    buffer_unit_num = 8
    unit_size = 8

    cluster_sizes = torch.tensor([[0, 1, 9, 0, 16, 8], [7, 0, 17, 8, 0, 16]], dtype=torch.int32)
    cluster_cumsum = torch.zeros((groups, n_centroids + 1), dtype=torch.int32)
    cluster_cumsum[:, 1:] = torch.cumsum(cluster_sizes, dim=1, dtype=torch.int32)
    cluster_cumsum_gpu = cluster_cumsum.to('cuda').contiguous()

    indices = torch.zeros((groups, index_size), dtype=torch.int64, device='cuda').contiguous()
    select_indices = indices[:, index_start:index_start + nprobe]
    page_indices1 = torch.full((groups, buffer_unit_num), -1, dtype=torch.int32, device='cuda').contiguous()
    page_indices2 = page_indices1.clone()
    page_sizes1 = torch.full((groups, buffer_unit_num), -1, dtype=torch.int32, device='cuda').contiguous()
    page_sizes2 = page_sizes1.clone()
    num_pages1 = torch.full((groups,), -1, dtype=torch.int32, device='cuda').contiguous()
    num_pages2 = num_pages1.clone()

    select_cluster_pages(select_indices, cluster_cumsum_gpu, nprobe, page_indices1, page_sizes1, num_pages1)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select_cluster_pages(select_indices, cluster_cumsum_gpu, nprobe, page_indices1, page_sizes1, num_pages1)

    for cluster_ids in ([[0, 2], [0, 2]], [[1, 4], [3, 5]], [[0, 3], [1, 4]]):
        select_indices.copy_(torch.tensor(cluster_ids, dtype=torch.int64, device='cuda'))
        torch.cuda.synchronize()
        start = time.time()
        graph.replay()
        torch.cuda.synchronize()
        cuda_time = time.time() - start

        torch.cuda.synchronize()
        start = time.time()
        for i in range(groups):
            copy_num = 0
            for j in range(nprobe):
                cluster_id = cluster_ids[i][j]
                copy_start_index = cluster_cumsum[i, cluster_id].item()
                copy_vector_num = cluster_sizes[i, cluster_id].item()
                for k in range(0, copy_vector_num, unit_size):
                    page_indices2[i, copy_num] = copy_start_index + k
                    page_sizes2[i, copy_num] = min(unit_size, copy_vector_num - k)
                    copy_num += 1
            num_pages2[i] = copy_num
        torch.cuda.synchronize()
        torch_time = time.time() - start
        print(f"select_cluster_pages cuda time: {cuda_time*1000:.3f} ms | torch time: {torch_time*1000:.3f} ms")

        assert (num_pages1 == num_pages2).all()
        for i in range(groups):
            copy_num = num_pages2[i].item()
            order1 = page_indices1[i, :copy_num].argsort()
            order2 = page_indices2[i, :copy_num].argsort()
            assert (page_indices1[i, :copy_num][order1] == page_indices2[i, :copy_num][order2]).all()
            assert (page_sizes1[i, :copy_num][order1] == page_sizes2[i, :copy_num][order2]).all()

    num_pages1.fill_(123)
    select_cluster_pages(select_indices, cluster_cumsum_gpu, 0, page_indices1, page_sizes1, num_pages1)
    torch.cuda.synchronize()
    assert (num_pages1 == 0).all()


if __name__ == "__main__":
    for _ in range(5):
        test_reorganize_vectors()
    test_reorganize_large_index()
    test_resident_page_selection()
    print("pass")
