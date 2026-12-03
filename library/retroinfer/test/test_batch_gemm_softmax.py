import math
import torch
from retroinfer_kernels import batch_gemm_softmax

DTYPES = (torch.bfloat16, torch.float16)
B, G, GS, NC, D = 15, 7, 3, 8200, 128  # NC must be a multiple of 8


def test_batch_gemm_softmax():
    """Verify FP32 centroid logits and fused reduce+mask scores against PyTorch."""
    bc = B * G
    alpha = 1.0 / math.sqrt(D)
    n_tiles = (NC + 255) // 256

    for dtype in DTYPES:
        mask_value = torch.finfo(dtype).min
        queries = torch.randn((bc, GS, D), device='cuda', dtype=dtype).contiguous()
        centroids = torch.randn((bc, NC, D), device='cuda', dtype=dtype).contiguous()
        gemm_o = torch.zeros((bc, GS, NC), device='cuda', dtype=torch.float32).contiguous()
        norm = torch.zeros((bc, GS, n_tiles), device='cuda', dtype=torch.float32).contiguous()
        sum_buf = torch.zeros((bc, GS, n_tiles), device='cuda', dtype=torch.float32).contiguous()
        dist = torch.zeros((bc, NC), device='cuda', dtype=dtype).contiguous()
        mask = (torch.rand((bc, NC), device='cuda') > 0.9).contiguous()

        # CUDA fused kernel: Q @ C^T -> FP32 logits (gemm_o) + softmax/sum/mask -> dist
        batch_gemm_softmax(queries, centroids, gemm_o, norm, sum_buf, dist, mask,
                           bc, GS, NC, D, alpha, mask_value)

        # PyTorch reference
        logits_ref = torch.bmm(queries.float(), centroids.float().transpose(1, 2)) * alpha
        probs_ref = torch.softmax(logits_ref.to(dtype).float(), dim=-1)
        dist_ref = torch.sum(probs_ref, dim=1).to(dtype)
        dist_ref.masked_fill_(mask, mask_value)

        assert gemm_o.shape == logits_ref.shape
        assert torch.allclose(gemm_o, logits_ref, atol=1e-4, rtol=1e-4), \
            f"logits max_diff={torch.max(torch.abs(gemm_o - logits_ref))}"
        assert dist.shape == dist_ref.shape
        assert torch.all(dist[mask] == mask_value), "masked positions should equal mask_value"
        unmasked = ~mask
        tol = 1e-3 if dtype == torch.float16 else 4e-3
        assert torch.allclose(dist[unmasked], dist_ref[unmasked], atol=tol, rtol=tol), \
            f"dist max_diff={torch.max(torch.abs(dist[unmasked] - dist_ref[unmasked]))}"


def benchmark(batch_size=16, group_num=8, group_size=4, n_clusters=8200, dim=128,
              dtype=torch.bfloat16, n_warmup=20, n_iter=200):
    """Compare CUDA kernel latency against PyTorch reference."""
    bc = batch_size * group_num
    alpha = 1.0 / math.sqrt(dim)
    mask_value = torch.finfo(dtype).min
    n_tiles = (n_clusters + 255) // 256

    queries = torch.randn((bc, group_size, dim), device='cuda', dtype=dtype).contiguous()
    centroids = torch.randn((bc, n_clusters, dim), device='cuda', dtype=dtype).contiguous()
    gemm_o = torch.zeros((bc, group_size, n_clusters), device='cuda', dtype=torch.float32).contiguous()
    norm = torch.zeros((bc, group_size, n_tiles), device='cuda', dtype=torch.float32).contiguous()
    sum_buf = torch.zeros((bc, group_size, n_tiles), device='cuda', dtype=torch.float32).contiguous()
    dist = torch.zeros((bc, n_clusters), device='cuda', dtype=dtype).contiguous()
    mask = (torch.rand((bc, n_clusters), device='cuda') > 0.9).contiguous()

    # PyTorch timing
    for _ in range(n_warmup):
        logits = torch.bmm(queries, centroids.transpose(1, 2)) * alpha
        torch.sum(torch.softmax(logits, dim=-1, dtype=torch.float32), dim=1).to(dtype).masked_fill_(mask, mask_value)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n_iter):
        logits = torch.bmm(queries, centroids.transpose(1, 2)) * alpha
        torch.sum(torch.softmax(logits, dim=-1, dtype=torch.float32), dim=1).to(dtype).masked_fill_(mask, mask_value)
    e.record()
    torch.cuda.synchronize()
    t_torch = s.elapsed_time(e) / n_iter

    # CUDA timing
    for _ in range(n_warmup):
        batch_gemm_softmax(queries, centroids, gemm_o, norm, sum_buf, dist, mask,
                           bc, group_size, n_clusters, dim, alpha, mask_value)
    torch.cuda.synchronize()
    s.record()
    for _ in range(n_iter):
        batch_gemm_softmax(queries, centroids, gemm_o, norm, sum_buf, dist, mask,
                           bc, group_size, n_clusters, dim, alpha, mask_value)
    e.record()
    torch.cuda.synchronize()
    t_cuda = s.elapsed_time(e) / n_iter

    print(f"Benchmark (B={batch_size}, G={group_num}, GS={group_size}, NC={n_clusters}, D={dim}):")
    print(f"  PyTorch: {t_torch:.4f} ms | CUDA: {t_cuda:.4f} ms | Speedup: {t_torch / t_cuda:.2f}x")


if __name__ == "__main__":
    torch.manual_seed(2025)
    for _ in range(10):
        test_batch_gemm_softmax()
    print("pass")
    benchmark()