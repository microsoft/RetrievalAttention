import torch
import math
from retroinfer_kernels import batch_gemm_softmax

DTYPES = (torch.bfloat16, torch.float16)
B, G, GS, NC, D = 15, 7, 3, 8200, 128   # NC should be multiple of 8


def torch_batch_gemm_softmax(A, B, mask, mask_value):
    """
    A: query vector, shape: (batch_size*group_num, group_size, dim), gpu torch tensor
    B: centroids vector, shape: (batch_size*group_num, n_clusters, dim), gpu torch tensor
    """
    logits = torch.bmm(A.float(), B.float().transpose(1, 2)) / math.sqrt(A.size(-1))
    probs = torch.softmax(logits.to(A.dtype).float(), dim=-1)
    dist = torch.sum(probs, dim=1).to(A.dtype)
    dist.masked_fill_(mask, mask_value)
    return logits, dist


def alloc_buffers(batch_size, group_num, group_size, n_clusters, dim, dtype):
    """Allocate all shared GPU buffers for testing."""
    bc = batch_size * group_num
    queries = torch.randn((bc, group_size, dim), device='cuda', dtype=dtype).contiguous()
    centroids = torch.randn((bc, n_clusters, dim), device='cuda', dtype=dtype).contiguous()
    gemm_o = torch.zeros((bc, group_size, n_clusters), device='cuda', dtype=torch.float32).contiguous()
    n_clusters_256 = (n_clusters + 256 - 1) // 256
    _norm = torch.zeros((bc, group_size, n_clusters_256), device='cuda', dtype=torch.float32).contiguous()
    _sum = torch.zeros((bc, group_size, n_clusters_256), device='cuda', dtype=torch.float32).contiguous()
    dist = torch.zeros((bc, n_clusters), device='cuda', dtype=dtype).contiguous()
    mask = (torch.rand((bc, n_clusters), device='cuda') > 0.9).contiguous()
    return dict(queries=queries, centroids=centroids, gemm_o=gemm_o,
                _norm=_norm, _sum=_sum, dist=dist, mask=mask, bc=bc)


# ===================== Correctness Tests =====================
def test_fused_softmax_reduce_mask():
    """Verify FP32 centroid logits and fused reduce+mask scores against PyTorch reference."""
    for dtype in DTYPES:
        mask_value = torch.finfo(dtype).min
        b = alloc_buffers(B, G, GS, NC, D, dtype)
        batch_gemm_softmax(b['queries'], b['centroids'], b['gemm_o'], b['_norm'], b['_sum'],
                           b['dist'], b['mask'], b['bc'], GS, NC, D, 1/math.sqrt(D), mask_value)
        logits_ref, dist_ref = torch_batch_gemm_softmax(b['queries'], b['centroids'], b['mask'], mask_value)
        assert b['gemm_o'].shape == logits_ref.shape
        assert torch.allclose(b['gemm_o'], logits_ref, atol=1e-4, rtol=1e-4), \
            f"logits max_diff={torch.max(torch.abs(b['gemm_o'] - logits_ref))}"
        assert b['dist'].shape == dist_ref.shape
        assert torch.all(b['dist'][b['mask']] == mask_value), "masked positions should be mask_value"
        unmasked = ~b['mask']
        tol = 1e-3 if dtype == torch.float16 else 4e-3
        assert torch.allclose(b['dist'][unmasked], dist_ref[unmasked], atol=tol, rtol=tol), \
            f"max_diff={torch.max(torch.abs(b['dist'][unmasked] - dist_ref[unmasked]))}"


# ===================== Benchmark =====================
def cuda_timer(fn, n_warmup, n_iter):
    """Measure GPU kernel time using CUDA events."""
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n_iter):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n_iter


def benchmark(batch_size=16, group_num=8, group_size=4, n_clusters=8200, dim=128,
              dtype=torch.bfloat16, n_warmup=20, n_iter=200):
    b = alloc_buffers(batch_size, group_num, group_size, n_clusters, dim, dtype)
    bc, alpha, mask_value = b['bc'], 1/math.sqrt(dim), torch.finfo(dtype).min
    Q, C = b['queries'], b['centroids']
    Go, N, S, Dist, Mask = b['gemm_o'], b['_norm'], b['_sum'], b['dist'], b['mask']

    def torch_pipeline():
        logits = torch.bmm(Q, C.transpose(1, 2)) * alpha
        probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
        out = torch.sum(probs, dim=1).to(dtype)
        out.masked_fill_(Mask, mask_value)
        return out

    def cuda_pipeline():
        batch_gemm_softmax(Q, C, Go, N, S, Dist, Mask, bc, group_size, n_clusters, dim, alpha, mask_value)

    t_torch = cuda_timer(torch_pipeline, n_warmup, n_iter)
    t_cuda  = cuda_timer(cuda_pipeline, n_warmup, n_iter)

    print(f"{'='*60}")
    print(f" Benchmark: batch={batch_size}, groups={group_num}, group_size={group_size},")
    print(f"            n_clusters={n_clusters}, dim={dim}, {n_iter} iters")
    print(f"{'='*60}")
    print(f" PyTorch: {t_torch:.4f} ms")
    print(f" CUDA:    {t_cuda:.4f} ms")
    print(f" Speedup: {t_torch/t_cuda:.2f}x  (saved {t_torch - t_cuda:.4f} ms)")
    print(f"{'='*60}")


if __name__ == "__main__":
    torch.manual_seed(2025)
    for _ in range(10):
        test_fused_softmax_reduce_mask()
    print("[PASS] fused reduce+mask correctness")

    benchmark()