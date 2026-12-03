import math
import time
import torch
from retroinfer_kernels import fused_sparse_attention

DIM = 128
DTYPES = (torch.float16, torch.bfloat16)


def torch_fused_attention(q, steady_k, steady_v, host_k, host_v, cache_k, cache_v,
                          logits, centroid_v, sizes, sigma, cluster_ids, nprobe,
                          hit_ids, hit_sizes, hit_counts, miss_ids, miss_sizes, miss_counts,
                          update_ids, update_counts, static_length):
    """Pure-PyTorch FP32 reference for exact tokens, estimated clusters, and cache admission."""
    groups, _, heads, dim = q.shape
    scale = 1.0 / math.sqrt(dim)
    static_len = int(static_length.item())
    host_k_gpu, host_v_gpu = host_k.to('cuda'), host_v.to('cuda')
    expected_k, expected_v = cache_k.clone(), cache_v.clone()

    # 1. Exact attention over steady zone + missed host pages + hit GPU cache pages
    ref_out = torch.zeros(groups, heads, dim, device='cuda', dtype=torch.float32)
    real_lse = torch.full((groups, heads), -torch.inf, device='cuda', dtype=torch.float32)
    for g in range(groups):
        k_chunks, v_chunks = [], []
        if static_len > 0:
            k_chunks.append(steady_k[g, :static_len])
            v_chunks.append(steady_v[g, :static_len])
        for page in range(int(miss_counts[g].item())):
            src, sz = int(miss_ids[g, page].item()), int(miss_sizes[g, page].item())
            if sz > 0:
                k_chunks.append(host_k_gpu[g, src:src + sz])
                v_chunks.append(host_v_gpu[g, src:src + sz])
        for page in range(int(hit_counts[g].item())):
            slot, sz = int(hit_ids[g, page].item()), int(hit_sizes[g, page].item())
            if sz > 0:
                k_chunks.append(cache_k[g, slot, :sz])
                v_chunks.append(cache_v[g, slot, :sz])
        for page in range(int(update_counts[g].item())):
            src, sz = int(miss_ids[g, page].item()), int(miss_sizes[g, page].item())
            dst = int(update_ids[g, page].item())
            if sz > 0:
                expected_k[g, dst, :sz] = host_k_gpu[g, src:src + sz]
                expected_v[g, dst, :sz] = host_v_gpu[g, src:src + sz]
        if k_chunks:
            k_all = torch.cat(k_chunks, dim=0).float()
            v_all = torch.cat(v_chunks, dim=0).float()
            scores = (q[g, 0].float() @ k_all.T) * scale
            lse = torch.logsumexp(scores, dim=-1)
            ref_out[g] = (scores - lse.unsqueeze(-1)).exp() @ v_all
            real_lse[g] = lse

    # 2. Second-order attention estimation over unselected clusters and LSE merge
    indices = cluster_ids[:, nprobe:]
    if indices.size(1) > 0:
        idx_exp = indices.unsqueeze(-1).expand(-1, -1, dim)
        est_sigma = torch.gather(sigma, 1, idx_exp).float()
        est_vsum = torch.gather(centroid_v, 1, idx_exp).float()
        mass = torch.gather(sizes, 1, indices).float()
        empty = ~(mass > 0)

        factor = 1.0 + torch.bmm(q[:, 0].float().square(), est_sigma.transpose(1, 2))
        factor.masked_fill_(empty[:, None], 0.0)
        scores = torch.gather(logits, 2, indices[:, None].expand(-1, heads, -1))
        scores.masked_fill_(empty[:, None], -torch.inf)
        shift = scores.amax(dim=-1, keepdim=True)
        shift.masked_fill_(torch.isneginf(shift), 0.0)
        weights = (scores - shift).exp() * factor

        numerator = torch.bmm(weights, est_vsum.masked_fill(empty[:, :, None], 0.0))
        denominator = torch.bmm(weights, mass.masked_fill(empty, 0.0).unsqueeze(-1)).squeeze(-1)
        total_lse = torch.logaddexp(real_lse, shift[:, :, 0] + denominator.log())
        real_scale = (real_lse - total_lse).exp().masked_fill(torch.isneginf(real_lse), 0.0)
        est_scale = (shift[:, :, 0] - total_lse).exp().masked_fill(denominator == 0, 0.0)
        ref_out = ref_out * real_scale[:, :, None] + numerator * est_scale[:, :, None]

    return ref_out[:, None], expected_k, expected_v


def test_fused_attention():
    """Verify fused_sparse_attention across dtypes, head tiles, splits, and CUDA Graph replay."""
    groups, capacity, cache_pages, host_length, centers, nprobe = 5, 12, 7, 181, 40, 3

    for dtype in DTYPES:
        tol = 2e-3 if dtype == torch.float16 else 1.6e-2

        for heads, estimates, static_len, splits_list, test_graph in (
            (4, 0, 0, (1, 3), False),       # no estimation & empty steady zone
            (7, 11, 69, (1, 3, 64), True),  # single head tile (<=8), unaligned length, tail splits + graph
            (17, 11, 65, (3,), True),       # multi head tile (>8) + graph
        ):
            # Build one grouped input covering:
            # group 0: empty, group 1: miss-only + admission, group 2: hit-only,
            # group 3: hit + miss + admission, group 4: large q/sigma (> FP16 range) & opposite-sign GQA heads.
            q = torch.randn(groups, 1, heads, DIM, device='cuda', dtype=dtype) * 0.3
            steady_k = torch.randn(groups, 83, DIM, device='cuda', dtype=dtype) * 0.3
            steady_v = torch.randn(groups, 83, DIM, device='cuda', dtype=dtype)
            host_k = torch.randn(groups, host_length, DIM, dtype=dtype, pin_memory=True)
            host_v = torch.randn(groups, host_length, DIM, dtype=dtype, pin_memory=True)
            cache_k = torch.randn(groups, cache_pages, 8, DIM, device='cuda', dtype=dtype)
            cache_v = torch.randn(groups, cache_pages, 8, DIM, device='cuda', dtype=dtype)
            centers_k = torch.randn(groups, centers, DIM, device='cuda', dtype=dtype) * 0.3
            sizes = torch.randint(0, 33, (groups, centers), device='cuda').to(dtype)
            sigma = torch.rand(groups, centers, DIM, device='cuda', dtype=dtype) * 0.01

            q[4, :, 0::2] = 16.0
            q[4, :, 1::2] = -16.0
            if heads >= 4:
                q[4, 0, 0, 0], q[4, 0, 3, 17] = 350.0, -400.0
            sigma[4].fill_(4.0)
            sizes[4].fill_(16.0)
            steady_k[4].zero_()
            host_k[4].zero_()
            cache_k[4].zero_()

            logits = torch.bmm(q[:, 0].float(), centers_k.float().transpose(1, 2)) / math.sqrt(DIM)
            logits[4].zero_()
            centroid_v = torch.randn_like(centers_k) * sizes.sqrt().unsqueeze(-1)
            cluster_ids = torch.stack([
                torch.randperm(centers, device='cuda')[:nprobe + estimates] for _ in range(groups)
            ])

            hit_counts = torch.tensor([0, 0, 3, 2, 4], device='cuda', dtype=torch.int32)
            miss_counts = torch.tensor([0, 3, 0, 4, 2], device='cuda', dtype=torch.int32)
            update_counts = miss_counts.clamp(max=2)
            hit_ids = torch.full((groups, capacity), -999, device='cuda', dtype=torch.int32)
            miss_ids = torch.full((groups, capacity), -999, device='cuda', dtype=torch.int32)
            update_ids = torch.full((groups, capacity), -999, device='cuda', dtype=torch.int32)
            hit_sizes = torch.zeros(groups, capacity, device='cuda', dtype=torch.int32)
            miss_sizes = torch.zeros(groups, capacity, device='cuda', dtype=torch.int32)
            for g in range(groups):
                for page in range(int(hit_counts[g])):
                    hit_ids[g, page], hit_sizes[g, page] = page, (g + 3 * page) % 9
                for page in range(int(miss_counts[g])):
                    miss_ids[g, page], miss_sizes[g, page] = page * 19 + g, (g + 2 * page) % 9
                for page in range(int(update_counts[g])):
                    update_ids[g, page] = page

            static_length = torch.tensor(static_len, device='cuda', dtype=torch.int32)
            out = torch.empty_like(q)
            orig_k, orig_v = cache_k.clone(), cache_v.clone()

            # Eager execution across split configurations
            for splits in splits_list:
                cache_k.copy_(orig_k)
                cache_v.copy_(orig_v)
                workspace = q.new_full((groups, splits, heads, DIM + 4), float('nan'), dtype=torch.float32)
                adm_pages = 0 if splits == 1 and heads <= 8 else cache_pages
                admission_k = cache_k.new_empty((groups, adm_pages, 8, DIM))
                admission_v = torch.empty_like(admission_k)

                torch.cuda.synchronize()
                start = time.time()
                ref_out, exp_k, exp_v = torch_fused_attention(
                    q, steady_k, steady_v, host_k, host_v, cache_k, cache_v,
                    logits, centroid_v, sizes, sigma, cluster_ids, nprobe,
                    hit_ids, hit_sizes, hit_counts, miss_ids, miss_sizes, miss_counts,
                    update_ids, update_counts, static_length,
                )
                torch.cuda.synchronize()
                torch_time = time.time() - start

                out.fill_(float('nan'))
                torch.cuda.synchronize()
                start = time.time()
                fused_sparse_attention(
                    q, steady_k, steady_v, host_k, host_v, cache_k, cache_v,
                    logits, centroid_v, sizes, sigma, cluster_ids, nprobe,
                    hit_ids, hit_sizes, hit_counts, miss_ids, miss_sizes, miss_counts,
                    update_ids, update_counts, static_length, admission_k, admission_v, workspace, out,
                )
                torch.cuda.synchronize()
                cuda_time = time.time() - start
                print(f"[{str(dtype).split('.')[-1]}, heads={heads}, splits={splits}] cuda time: {cuda_time*1000:.3f} ms | torch time: {torch_time*1000:.3f} ms")

                assert torch.isfinite(out).all()
                assert torch.allclose(out.float(), ref_out, atol=tol, rtol=tol), \
                    f"max_diff={(out.float() - ref_out).abs().max().item()}"
                assert torch.equal(cache_k, exp_k) and torch.equal(cache_v, exp_v)

            # CUDA Graph capture & replay with mutated dynamic inputs
            if test_graph:
                splits = splits_list[0]
                workspace = q.new_full((groups, splits, heads, DIM + 4), float('nan'), dtype=torch.float32)
                adm_pages = 0 if splits == 1 and heads <= 8 else cache_pages
                admission_k = cache_k.new_empty((groups, adm_pages, 8, DIM))
                admission_v = torch.empty_like(admission_k)
                orig_hits, orig_misses = hit_counts.clone(), miss_counts.clone()

                fused_sparse_attention(
                    q, steady_k, steady_v, host_k, host_v, cache_k, cache_v,
                    logits, centroid_v, sizes, sigma, cluster_ids, nprobe,
                    hit_ids, hit_sizes, hit_counts, miss_ids, miss_sizes, miss_counts,
                    update_ids, update_counts, static_length, admission_k, admission_v, workspace, out,
                )
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    fused_sparse_attention(
                        q, steady_k, steady_v, host_k, host_v, cache_k, cache_v,
                        logits, centroid_v, sizes, sigma, cluster_ids, nprobe,
                        hit_ids, hit_sizes, hit_counts, miss_ids, miss_sizes, miss_counts,
                        update_ids, update_counts, static_length, admission_k, admission_v, workspace, out,
                    )

                for length, has_hits, has_misses in ((0, False, False), (7, True, True)):
                    static_length.fill_(length)
                    hit_counts.copy_(orig_hits if has_hits else torch.zeros_like(orig_hits))
                    miss_counts.copy_(orig_misses if has_misses else torch.zeros_like(orig_misses))
                    update_counts.copy_(miss_counts.clamp(max=2))
                    cache_k.copy_(orig_k)
                    cache_v.copy_(orig_v)
                    workspace.fill_(float('nan'))
                    q.normal_(0, 0.3)
                    logits.copy_(torch.bmm(q[:, 0].float(), centers_k.float().transpose(1, 2)) / math.sqrt(DIM))

                    ref_out, exp_k, exp_v = torch_fused_attention(
                        q, steady_k, steady_v, host_k, host_v, cache_k, cache_v,
                        logits, centroid_v, sizes, sigma, cluster_ids, nprobe,
                        hit_ids, hit_sizes, hit_counts, miss_ids, miss_sizes, miss_counts,
                        update_ids, update_counts, static_length,
                    )
                    out.fill_(float('nan'))
                    graph.replay()
                    assert torch.isfinite(out).all()
                    assert torch.allclose(out.float(), ref_out, atol=tol, rtol=tol), \
                        f"graph max_diff={(out.float() - ref_out).abs().max().item()}"
                    assert torch.equal(cache_k, exp_k) and torch.equal(cache_v, exp_v)


if __name__ == "__main__":
    torch.manual_seed(2025)
    torch.backends.cuda.matmul.allow_tf32 = False
    test_fused_attention()
    print("pass")
