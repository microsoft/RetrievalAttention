import math
import torch
from retroinfer_kernels import attention_workspace, fused_sparse_attention

DIM = 128
DTYPES = (torch.float16, torch.bfloat16)


def gen_inputs(dtype, heads=7, estimates=11, static_length=69):
    """Build one input packing empty/hit-only/miss-only/mixed pages, admission, zero-size clusters and large q/sigma."""
    dim = DIM
    groups, capacity, cache_pages, host_length, centers, nprobe = 5, 12, 7, 181, 40, 3
    q = torch.randn(groups, 1, heads, dim, device='cuda', dtype=dtype) * 0.3
    steady_k = torch.randn(groups, 83, dim, device='cuda', dtype=dtype) * 0.3
    steady_v = torch.randn(groups, 83, dim, device='cuda', dtype=dtype)
    host_k = torch.randn(groups, host_length, dim, dtype=dtype, pin_memory=True)
    host_v = torch.randn(groups, host_length, dim, dtype=dtype, pin_memory=True)
    cache_k = torch.randn(groups, cache_pages, 8, dim, device='cuda', dtype=dtype)
    cache_v = torch.randn(groups, cache_pages, 8, dim, device='cuda', dtype=dtype)
    centers_k = torch.randn(groups, centers, dim, device='cuda', dtype=dtype) * 0.3
    sizes = torch.randint(0, 33, (groups, centers), device='cuda').to(dtype)
    sigma = torch.rand(groups, centers, dim, device='cuda', dtype=dtype) * 0.01

    # Group 4 stresses FP32 variance correction (1 + q^2 @ sigma > FP16 max) and opposite-sign GQA heads.
    q[4, :, 0::2] = 16.0
    q[4, :, 1::2] = -16.0
    if heads >= 4:
        q[4, 0, 0, 0] = 350.0
        q[4, 0, 3, 17] = -400.0
    sigma[4].fill_(4.0)
    sizes[4].fill_(16.0)
    steady_k[4].zero_()
    host_k[4].zero_()
    cache_k[4].zero_()

    logits = torch.bmm(q[:, 0].float(), centers_k.float().transpose(1, 2)) / math.sqrt(dim)
    logits[4].zero_()
    centroid_v = torch.randn_like(centers_k) * sizes.sqrt().unsqueeze(-1)
    cluster_ids = torch.stack([
        torch.randperm(centers, device='cuda')[:nprobe + estimates] for _ in range(groups)
    ])

    # Groups cover: (0) empty, (1) miss-only + direct admission, (2) hit-only, (3-4) hit + miss + admission.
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
            hit_ids[g, page] = page
            hit_sizes[g, page] = (g + 3 * page) % 9
        for page in range(int(miss_counts[g])):
            miss_ids[g, page] = page * 19 + g
            miss_sizes[g, page] = (g + 2 * page) % 9
        for page in range(int(update_counts[g])):
            update_ids[g, page] = page

    return {
        'q': q, 'steady_k': steady_k, 'steady_v': steady_v,
        'host_k': host_k, 'host_v': host_v, 'cache_k': cache_k, 'cache_v': cache_v,
        'centers': centers_k, 'logits': logits, 'centroid_v': centroid_v,
        'sizes': sizes, 'sigma': sigma, 'cluster_ids': cluster_ids, 'nprobe': nprobe,
        'hit_ids': hit_ids, 'hit_sizes': hit_sizes, 'hit_counts': hit_counts,
        'miss_ids': miss_ids, 'miss_sizes': miss_sizes, 'miss_counts': miss_counts,
        'update_ids': update_ids, 'update_counts': update_counts,
        'static_length': torch.tensor(static_length, device='cuda', dtype=torch.int32),
        'admission_k': torch.empty(groups, cache_pages, 8, dim, device='cuda', dtype=dtype),
        'admission_v': torch.empty(groups, cache_pages, 8, dim, device='cuda', dtype=dtype),
        'workspace': attention_workspace(q, groups, heads, dim, 83 + capacity * 8 + estimates + 7),
        'out': torch.empty_like(q),
    }


def set_splits(p, splits):
    groups, _, heads, dim = p['q'].shape
    p['workspace'] = p['q'].new_full((groups, splits, heads, dim + 4), float('nan'), dtype=torch.float32)
    pages = 0 if splits == 1 and heads <= 8 else p['cache_k'].size(1)
    p['admission_k'] = p['cache_k'].new_empty((groups, pages, 8, dim))
    p['admission_v'] = torch.empty_like(p['admission_k'])


def run_fused(p):
    fused_sparse_attention(
        p['q'], p['steady_k'], p['steady_v'], p['host_k'], p['host_v'],
        p['cache_k'], p['cache_v'], p['logits'], p['centroid_v'], p['sizes'],
        p['sigma'], p['cluster_ids'], p['nprobe'],
        p['hit_ids'], p['hit_sizes'], p['hit_counts'],
        p['miss_ids'], p['miss_sizes'], p['miss_counts'],
        p['update_ids'], p['update_counts'], p['static_length'],
        p['admission_k'], p['admission_v'], p['workspace'], p['out'],
    )


def torch_fused_reference(p):
    """Pure-PyTorch FP32 reference for exact tokens, estimated clusters, and cache writes."""
    groups, _, heads, dim = p['q'].shape
    scale = 1.0 / math.sqrt(dim)
    static_len = int(p['static_length'].item())
    host_k = p['host_k'].to('cuda')
    host_v = p['host_v'].to('cuda')
    expected_k, expected_v = p['cache_k'].clone(), p['cache_v'].clone()

    ref_out = torch.zeros(groups, heads, dim, device='cuda', dtype=torch.float32)
    real_lse = torch.full((groups, heads), -torch.inf, device='cuda', dtype=torch.float32)

    for g in range(groups):
        k_chunks, v_chunks = [], []
        if static_len > 0:
            k_chunks.append(p['steady_k'][g, :static_len])
            v_chunks.append(p['steady_v'][g, :static_len])
        for page in range(int(p['miss_counts'][g].item())):
            src, sz = int(p['miss_ids'][g, page].item()), int(p['miss_sizes'][g, page].item())
            if sz > 0:
                k_chunks.append(host_k[g, src:src + sz])
                v_chunks.append(host_v[g, src:src + sz])
        for page in range(int(p['hit_counts'][g].item())):
            slot, sz = int(p['hit_ids'][g, page].item()), int(p['hit_sizes'][g, page].item())
            if sz > 0:
                k_chunks.append(p['cache_k'][g, slot, :sz])
                v_chunks.append(p['cache_v'][g, slot, :sz])
        for page in range(int(p['update_counts'][g].item())):
            src, sz = int(p['miss_ids'][g, page].item()), int(p['miss_sizes'][g, page].item())
            dst = int(p['update_ids'][g, page].item())
            if sz > 0:
                expected_k[g, dst, :sz] = host_k[g, src:src + sz]
                expected_v[g, dst, :sz] = host_v[g, src:src + sz]
        if k_chunks:
            k_all = torch.cat(k_chunks, dim=0).float()
            v_all = torch.cat(v_chunks, dim=0).float()
            scores = (p['q'][g, 0].float() @ k_all.T) * scale
            lse = torch.logsumexp(scores, dim=-1)
            probs = (scores - lse.unsqueeze(-1)).exp()
            ref_out[g] = probs @ v_all
            real_lse[g] = lse

    indices = p['cluster_ids'][:, p['nprobe']:]
    if indices.size(1) > 0:
        idx_exp = indices.unsqueeze(-1).expand(-1, -1, dim)
        sigma = torch.gather(p['sigma'], 1, idx_exp).float()
        value_sum = torch.gather(p['centroid_v'], 1, idx_exp).float()
        mass = torch.gather(p['sizes'], 1, indices).float()
        empty = ~(mass > 0)
        factor = 1.0 + torch.bmm(p['q'][:, 0].float().square(), sigma.transpose(1, 2))
        factor.masked_fill_(empty[:, None], 0.0)
        scores = torch.gather(p['logits'], 2, indices[:, None].expand(-1, heads, -1))
        scores.masked_fill_(empty[:, None], -torch.inf)
        shift = scores.amax(dim=-1, keepdim=True)
        shift.masked_fill_(torch.isneginf(shift), 0.0)
        weights = (scores - shift).exp() * factor
        numerator = torch.bmm(weights, value_sum.masked_fill(empty[:, :, None], 0.0))
        denominator = torch.bmm(weights, mass.masked_fill(empty, 0.0).unsqueeze(-1)).squeeze(-1)
        total_lse = torch.logaddexp(real_lse, shift[:, :, 0] + denominator.log())
        real_scale = (real_lse - total_lse).exp().masked_fill(torch.isneginf(real_lse), 0.0)
        est_scale = (shift[:, :, 0] - total_lse).exp().masked_fill(denominator == 0, 0.0)
        ref_out = ref_out * real_scale[:, :, None] + numerator * est_scale[:, :, None]

    return ref_out[:, None], expected_k, expected_v


def check_fused(p, graph=None):
    ref_out, expected_k, expected_v = torch_fused_reference(p)
    p['out'].fill_(float('nan'))
    if graph is None:
        run_fused(p)
    else:
        graph.replay()
    assert p['out'].shape == ref_out.shape and torch.isfinite(p['out']).all()
    tol = 2e-3 if p['out'].dtype == torch.float16 else 1.6e-2
    assert torch.allclose(p['out'].float(), ref_out, atol=tol, rtol=tol), \
        f"max_diff={(p['out'].float() - ref_out).abs().max().item()}"
    assert torch.equal(p['cache_k'], expected_k)
    assert torch.equal(p['cache_v'], expected_v)


def test_fused_attention():
    """Verify fused sparse attention across dtypes, head tiles, splits, and CUDA Graph replay."""
    for dtype in DTYPES:
        for heads, estimates, static_len, splits_list in (
            (4, 0, 0, (1, 3)),        # no-estimation & empty steady KV
            (7, 11, 69, (1, 3, 64)),  # single head tile (<=8), unaligned length, tail splits
            (17, 11, 65, (3,)),       # multi head tile (>8)
        ):
            p = gen_inputs(dtype, heads, estimates, static_len)
            orig_k, orig_v = p['cache_k'].clone(), p['cache_v'].clone()
            for splits in splits_list:
                p['cache_k'].copy_(orig_k)
                p['cache_v'].copy_(orig_v)
                set_splits(p, splits)
                check_fused(p)

        # CUDA Graph capture & replay with mutated lengths, hit/miss counts, and queries.
        for heads, splits in ((7, 1), (17, 3)):
            p = gen_inputs(dtype, heads=heads)
            set_splits(p, splits)
            orig_k, orig_v = p['cache_k'].clone(), p['cache_v'].clone()
            orig_hits, orig_misses = p['hit_counts'].clone(), p['miss_counts'].clone()
            run_fused(p)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_fused(p)

            for length, has_hits, has_misses in ((0, False, False), (7, True, True)):
                p['static_length'].fill_(length)
                p['hit_counts'].copy_(orig_hits if has_hits else torch.zeros_like(orig_hits))
                p['miss_counts'].copy_(orig_misses if has_misses else torch.zeros_like(orig_misses))
                p['update_counts'].copy_(p['miss_counts'].clamp(max=2))
                p['cache_k'].copy_(orig_k)
                p['cache_v'].copy_(orig_v)
                p['workspace'].fill_(float('nan'))
                p['q'].normal_(0, 0.3)
                p['logits'].copy_(
                    torch.bmm(p['q'][:, 0].float(), p['centers'].float().transpose(1, 2)) / math.sqrt(DIM)
                )
                check_fused(p, graph)


if __name__ == "__main__":
    torch.manual_seed(2025)
    torch.backends.cuda.matmul.allow_tf32 = False
    test_fused_attention()
    print("[PASS] fused sparse attention and CUDA Graph")
