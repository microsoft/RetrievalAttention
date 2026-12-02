import torch
import triton
import triton.language as tl


@triton.jit
def _triton_assign_kernel(
    K, X, M, C,  # data, centroids, max_idx, cluster_cnt
    stride_kz, stride_kn, stride_kd,
    stride_xz, stride_xk, stride_xd,
    stride_mz, stride_mn,
    stride_cz, stride_ck,
    num_tokens, num_centroids,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr,
):
    start_n = tl.program_id(0) * BLOCK_N
    batch_idx = tl.program_id(1).to(tl.int64)

    if start_n >= num_tokens:
        return

    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_d = tl.arange(0, BLOCK_D)
    n_mask = offs_n < num_tokens

    k_ptrs = K + batch_idx * stride_kz + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
    x_ptrs = X + batch_idx * stride_xz + offs_k[:, None] * stride_xk + offs_d[None, :] * stride_xd
    m_ptrs = M + batch_idx * stride_mz + offs_n * stride_mn
    c_ptrs = C + batch_idx * stride_cz

    k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.)  # [BLOCK_N, BLOCK_D]
    max_val = tl.full([BLOCK_N], -float("inf"), dtype=tl.float32)
    max_idx = tl.zeros([BLOCK_N], dtype=tl.int32)

    # Assign each token to its max-inner-product centroid and record scalar cluster counts.
    for start_k in tl.range(0, num_centroids, BLOCK_K):
        k_mask = (start_k + offs_k) < num_centroids
        x = tl.load(x_ptrs, mask=k_mask[:, None], other=0.)  # [BLOCK_K, BLOCK_D]
        ip = tl.dot(k, tl.trans(x))  # [BLOCK_N, BLOCK_K], fp32 accumulator
        ip = tl.where(k_mask[None, :], ip, -float("inf"))
        tmp_max_val, tmp_max_idx = tl.max(ip, axis=1, return_indices=True)
        tmp_max_idx += start_k
        max_idx = tl.where(tmp_max_val > max_val, tmp_max_idx, max_idx)
        max_val = tl.maximum(tmp_max_val, max_val)
        x_ptrs += BLOCK_K * stride_xk

    tl.store(m_ptrs, max_idx, mask=n_mask)
    tl.atomic_add(c_ptrs + max_idx * stride_ck, tl.zeros_like(max_idx) + 1, mask=n_mask, sem='relaxed')


@triton.jit
def _triton_build_csr_kernel(
    M, I, W,  # max_idx, flat_indices, write_offsets
    stride_mz, stride_mn,
    stride_iz, stride_in,
    stride_wz, stride_wk,
    num_tokens,
    BLOCK_N: tl.constexpr,
):
    # Scatter token IDs into a flat CSR buffer using per-cluster write cursors.
    start_n = tl.program_id(0) * BLOCK_N
    batch_idx = tl.program_id(1).to(tl.int64)

    if start_n >= num_tokens:
        return

    offs_n = start_n + tl.arange(0, BLOCK_N)
    n_mask = offs_n < num_tokens

    max_idx = tl.load(M + batch_idx * stride_mz + offs_n * stride_mn, mask=n_mask, other=0)
    pos = tl.atomic_add(
        W + batch_idx * stride_wz + max_idx * stride_wk,
        tl.zeros_like(max_idx) + 1,
        mask=n_mask,
        sem='relaxed',
    )
    tl.store(I + batch_idx * stride_iz + pos * stride_in, offs_n, mask=n_mask)


@triton.jit
def _triton_csr_update_centroids_kernel(
    K, X, I, OFF, CSIZE,  # data, centroids, flat_indices, cluster_offsets, cluster_size
    stride_kz, stride_kn, stride_kd,
    stride_xz, stride_xk, stride_xd,
    stride_iz, stride_in,
    stride_oz, stride_ok,
    stride_csz, stride_csk,
    BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    cluster_id = tl.program_id(0).to(tl.int64)
    batch_idx = tl.program_id(1).to(tl.int64)

    # Gather-reduce one cluster per CTA (atomic-free); empty clusters keep their previous centroid.
    cs = tl.load(CSIZE + batch_idx * stride_csz + cluster_id * stride_csk)
    if cs <= 0:
        return

    start_off = tl.load(OFF + batch_idx * stride_oz + cluster_id * stride_ok)
    offs_d = tl.arange(0, BLOCK_D)

    idx_base = I + batch_idx * stride_iz + start_off * stride_in
    key_base = K + batch_idx * stride_kz

    k_sum = tl.zeros([BLOCK_D], dtype=tl.float32)
    for start_s in range(0, cs, BLOCK_S):
        offs_s = start_s + tl.arange(0, BLOCK_S)
        s_mask = offs_s < cs
        token_ids = tl.load(idx_base + offs_s * stride_in, mask=s_mask, other=0)
        keys = tl.load(
            key_base + token_ids[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=s_mask[:, None], other=0.,
        )
        k_sum += tl.sum(keys.to(tl.float32), axis=0)

    x = k_sum / cs.to(tl.float32)
    if NORMALIZE:
        norm = tl.sqrt(tl.sum(x * x, axis=0))
        x = tl.where(norm > 0.0, x / norm, x)

    tl.store(X + batch_idx * stride_xz + cluster_id * stride_xk + offs_d * stride_xd, x.to(X.type.element_ty))


@triton.jit
def _triton_reverse_index_kernel(
    M, I, C,  # max_idx, clusters, cluster_size
    stride_mz, stride_mn,
    stride_iz, stride_ik, stride_in,
    stride_cz, stride_ck,
    num_tokens,
    BLOCK_N: tl.constexpr,
):
    start_n = tl.program_id(0) * BLOCK_N
    batch_idx = tl.program_id(1).to(tl.int64)

    if start_n >= num_tokens:
        return

    offs_n = start_n + tl.arange(0, BLOCK_N)
    n_mask = offs_n < num_tokens

    m_ptrs = M + batch_idx * stride_mz + offs_n * stride_mn
    i_ptrs = I + batch_idx * stride_iz
    c_ptrs = C + batch_idx * stride_cz

    max_idx = tl.load(m_ptrs, mask=n_mask, other=0)
    cnt = tl.atomic_add(c_ptrs + max_idx * stride_ck, tl.zeros_like(max_idx) + 1, mask=n_mask, sem='relaxed')
    tl.store(i_ptrs + max_idx * stride_ik + cnt * stride_in, offs_n, mask=n_mask)


@triton.jit
def _triton_final_cluster_reduce_kernel(
    K, V, X, VSUM, SIGMA, IDX, CSIZE,
    stride_kz, stride_kn, stride_kd,
    stride_vz, stride_vn, stride_vd,
    stride_xz, stride_xk, stride_xd,
    stride_vsz, stride_vsk, stride_vsd,
    stride_sz, stride_sk, stride_sd,
    stride_iz, stride_ik, stride_in,
    stride_csz, stride_csk,
    BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
    COMPUTE_SIGMA: tl.constexpr,
):
    cluster_id = tl.program_id(0).to(tl.int64)
    batch_idx = tl.program_id(1).to(tl.int64)

    offs_d = tl.arange(0, BLOCK_D)
    cs = tl.load(CSIZE + batch_idx * stride_csz + cluster_id * stride_csk)

    # Fused per-cluster reduction: compute centroid, value_sum, and optional sigma^2 in one kernel.
    vsum_ptrs = VSUM + batch_idx * stride_vsz + cluster_id * stride_vsk + offs_d * stride_vsd
    if cs <= 0:
        # Preserve previous centroid for empty clusters; zero out value_sum and sigma^2.
        zeros = tl.zeros([BLOCK_D], dtype=tl.float32)
        tl.store(vsum_ptrs, zeros.to(VSUM.type.element_ty))
        if COMPUTE_SIGMA:
            sigma_ptrs = SIGMA + batch_idx * stride_sz + cluster_id * stride_sk + offs_d * stride_sd
            tl.store(sigma_ptrs, zeros.to(SIGMA.type.element_ty))
        return

    idx_base = IDX + batch_idx * stride_iz + cluster_id * stride_ik
    key_base = K + batch_idx * stride_kz
    val_base = V + batch_idx * stride_vz
    x_ptrs = X + batch_idx * stride_xz + cluster_id * stride_xk + offs_d * stride_xd

    if cs <= BLOCK_S:
        # Single-pass fast path: compute centroid & sigma from keys before loading values to keep register pressure low.
        offs_s = tl.arange(0, BLOCK_S)
        s_mask = offs_s < cs
        token_ids = tl.load(idx_base + offs_s * stride_in, mask=s_mask, other=0)
        keys = tl.load(
            key_base + token_ids[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=s_mask[:, None], other=0.,
        )
        centroid = (tl.sum(keys.to(tl.float32), axis=0) / cs.to(tl.float32)).to(X.type.element_ty)
        tl.store(x_ptrs, centroid)

        if COMPUTE_SIGMA:
            diff = (keys - centroid[None, :]).to(tl.float32)
            diff_sq = diff * diff
            sigma_acc = tl.sum(tl.where(s_mask[:, None], diff_sq, 0.0), axis=0)
            denom = tl.maximum(cs.to(tl.float32) * 2.0 * BLOCK_D, 1e-6)
            sigma_ptrs = SIGMA + batch_idx * stride_sz + cluster_id * stride_sk + offs_d * stride_sd
            tl.store(sigma_ptrs, (sigma_acc / denom).to(SIGMA.type.element_ty))

        vals = tl.load(
            val_base + token_ids[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=s_mask[:, None], other=0.,
        )
        tl.store(vsum_ptrs, tl.sum(vals.to(tl.float32), axis=0).to(VSUM.type.element_ty))
    else:
        # Two-pass path for large clusters (cs > BLOCK_S) to keep variance numerically stable.
        k_sum = tl.zeros([BLOCK_D], dtype=tl.float32)
        v_sum = tl.zeros([BLOCK_D], dtype=tl.float32)
        for start_s in range(0, cs, BLOCK_S):
            offs_s = start_s + tl.arange(0, BLOCK_S)
            s_mask = offs_s < cs
            token_ids = tl.load(idx_base + offs_s * stride_in, mask=s_mask, other=0)
            keys = tl.load(
                key_base + token_ids[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=s_mask[:, None], other=0.,
            )
            k_sum += tl.sum(keys.to(tl.float32), axis=0)
            vals = tl.load(
                val_base + token_ids[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=s_mask[:, None], other=0.,
            )
            v_sum += tl.sum(vals.to(tl.float32), axis=0)

        centroid = (k_sum / cs.to(tl.float32)).to(X.type.element_ty)
        tl.store(x_ptrs, centroid)
        tl.store(vsum_ptrs, v_sum.to(VSUM.type.element_ty))

        if COMPUTE_SIGMA:
            sigma_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            for start_s in range(0, cs, BLOCK_S):
                offs_s = start_s + tl.arange(0, BLOCK_S)
                s_mask = offs_s < cs
                token_ids = tl.load(idx_base + offs_s * stride_in, mask=s_mask, other=0)
                keys = tl.load(
                    key_base + token_ids[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                    mask=s_mask[:, None], other=0.,
                )
                diff = (keys - centroid[None, :]).to(tl.float32)
                diff_sq = diff * diff
                sigma_acc += tl.sum(tl.where(s_mask[:, None], diff_sq, 0.0), axis=0)
            denom = tl.maximum(cs.to(tl.float32) * 2.0 * BLOCK_D, 1e-6)
            sigma_ptrs = SIGMA + batch_idx * stride_sz + cluster_id * stride_sk + offs_d * stride_sd
            tl.store(sigma_ptrs, (sigma_acc / denom).to(SIGMA.type.element_ty))


def triton_assign(
    data: torch.Tensor,         # [batch_size, num_tokens, dim]
    centroids: torch.Tensor,    # [batch_size, num_centroids, dim]
    max_idx: torch.Tensor,      # [batch_size, num_tokens]
    cluster_cnt: torch.Tensor,  # [batch_size, num_centroids]
):
    batch_size, num_tokens, dim = data.shape
    num_centroids = centroids.shape[1]
    cluster_cnt.zero_()
    block_N = 128
    block_K = 64
    _triton_assign_kernel[(triton.cdiv(num_tokens, block_N), batch_size, 1)](
        data, centroids, max_idx, cluster_cnt,
        data.stride(0), data.stride(1), data.stride(2),
        centroids.stride(0), centroids.stride(1), centroids.stride(2),
        max_idx.stride(0), max_idx.stride(1),
        cluster_cnt.stride(0), cluster_cnt.stride(1),
        num_tokens, num_centroids,
        BLOCK_N=block_N, BLOCK_K=block_K, BLOCK_D=dim,
        num_warps=4, num_stages=2,
    )


def triton_k_means_step(
    data: torch.Tensor,         # [batch_size, num_tokens, dim]
    centroids: torch.Tensor,    # [batch_size, num_centroids, dim]
    max_idx: torch.Tensor,      # [batch_size, num_tokens]
    cluster_cnt: torch.Tensor,  # [batch_size, num_centroids]
    flat_idx: torch.Tensor,     # [batch_size, num_tokens]
    normalize_centroids: bool = True,
):
    batch_size, num_tokens, dim = data.shape
    num_centroids = centroids.shape[1]

    triton_assign(data, centroids, max_idx, cluster_cnt)

    # Exclusive prefix sum gives CSR offsets without CPU-GPU sync.
    offsets = torch.cumsum(cluster_cnt, dim=-1, dtype=torch.int32) - cluster_cnt
    write_pos = offsets.clone()
    _triton_build_csr_kernel[(triton.cdiv(num_tokens, 128), batch_size, 1)](
        max_idx, flat_idx, write_pos,
        max_idx.stride(0), max_idx.stride(1),
        flat_idx.stride(0), flat_idx.stride(1),
        write_pos.stride(0), write_pos.stride(1),
        num_tokens,
        BLOCK_N=128,
        num_warps=4, num_stages=1,
    )
    del write_pos

    _triton_csr_update_centroids_kernel[(num_centroids, batch_size)](
        data, centroids, flat_idx, offsets, cluster_cnt,
        data.stride(0), data.stride(1), data.stride(2),
        centroids.stride(0), centroids.stride(1), centroids.stride(2),
        flat_idx.stride(0), flat_idx.stride(1),
        offsets.stride(0), offsets.stride(1),
        cluster_cnt.stride(0), cluster_cnt.stride(1),
        BLOCK_S=32, BLOCK_D=dim,
        NORMALIZE=normalize_centroids,
        num_warps=1, num_stages=1,
    )
    return centroids


def triton_reverse_index(
    max_idx: torch.Tensor,  # [batch_size, num_tokens]
    num_centroids: int,
    max_cluster_size: int,
):
    batch_size, num_tokens = max_idx.shape
    clusters = torch.zeros((batch_size, num_centroids, max_cluster_size), dtype=torch.int32, device=max_idx.device)
    cluster_size = torch.zeros((batch_size, num_centroids), dtype=torch.int32, device=max_idx.device)
    block_N = 128
    _triton_reverse_index_kernel[(triton.cdiv(num_tokens, block_N), batch_size, 1)](
        max_idx, clusters, cluster_size,
        max_idx.stride(0), max_idx.stride(1),
        clusters.stride(0), clusters.stride(1), clusters.stride(2),
        cluster_size.stride(0), cluster_size.stride(1),
        num_tokens, BLOCK_N=block_N,
        num_warps=4, num_stages=1,
    )
    return clusters, cluster_size


def triton_final_cluster_reduce(
    key: torch.Tensor,          # [batch_size, num_tokens, head_dim]
    value: torch.Tensor,        # [batch_size, num_tokens, head_dim]
    centroids: torch.Tensor,    # [batch_size, num_centroids, head_dim]
    clusters: torch.Tensor,     # [batch_size, num_centroids, max_cluster_size]
    cluster_size: torch.Tensor, # [batch_size, num_centroids]
    compute_sigma: bool = False,
):
    batch_size, _, head_dim = key.shape
    num_centroids = centroids.shape[1]

    value_sum = torch.empty((batch_size, num_centroids, head_dim), dtype=value.dtype, device=value.device)
    sigma_squareds = torch.empty((batch_size, num_centroids, head_dim), dtype=key.dtype, device=key.device)\
                     if compute_sigma else value_sum

    _triton_final_cluster_reduce_kernel[(num_centroids, batch_size)](
        key, value, centroids, value_sum, sigma_squareds, clusters, cluster_size,
        key.stride(0), key.stride(1), key.stride(2),
        value.stride(0), value.stride(1), value.stride(2),
        centroids.stride(0), centroids.stride(1), centroids.stride(2),
        value_sum.stride(0), value_sum.stride(1), value_sum.stride(2),
        sigma_squareds.stride(0), sigma_squareds.stride(1), sigma_squareds.stride(2),
        clusters.stride(0), clusters.stride(1), clusters.stride(2),
        cluster_size.stride(0), cluster_size.stride(1),
        BLOCK_S=32, BLOCK_D=head_dim,
        COMPUTE_SIGMA=compute_sigma,
        num_warps=1, num_stages=1,
    )

    if compute_sigma:
        return centroids, value_sum, sigma_squareds
    return centroids, value_sum


def segment_k_means(
    key: torch.Tensor,    # [batch_size*kv_head_num, num_tokens, head_dim]
    value: torch.Tensor,  # [batch_size*kv_head_num, num_tokens, head_dim]
    num_centroids: int,
    num_iters: int = 10,
    num_segments: int = 1,
    compute_sigma: bool = False,
):
    with torch.cuda.device(key.device):
        batch_size, num_tokens, head_dim = key.shape

        # initialize centroids uniformly
        centroid_indices = torch.arange(num_centroids, dtype=torch.float32, device=key.device) * (num_tokens / num_centroids)
        centroid_indices += num_tokens / num_centroids / 2
        centroid_indices = centroid_indices.to(torch.int64)
        centroids = torch.index_select(key, dim=1, index=centroid_indices)

        assert num_centroids % num_segments == 0
        num_tokens_per_segment = num_tokens // num_segments
        num_centroids_per_segment = num_centroids // num_segments

        # segment-wise k-means iterations
        if num_iters > 1 and num_tokens_per_segment > 0:
            data = key[:, :num_tokens_per_segment * num_segments].reshape((-1, num_tokens_per_segment, head_dim))
            centroids = centroids.reshape((-1, num_centroids_per_segment, head_dim))
            max_idx = torch.empty((data.shape[0], data.shape[1]), dtype=torch.int32, device=data.device)
            cluster_cnt = torch.empty((data.shape[0], num_centroids_per_segment), dtype=torch.int32, device=data.device)
            flat_idx = torch.empty((data.shape[0], data.shape[1]), dtype=torch.int32, device=data.device)
            for _ in range(num_iters - 1):
                centroids = triton_k_means_step(data, centroids, max_idx, cluster_cnt, flat_idx, normalize_centroids=True)
            del data, max_idx, cluster_cnt, flat_idx

        # final global assignment and fused cluster reduction
        data = key.reshape((-1, num_tokens, head_dim))
        val = value.reshape((-1, num_tokens, head_dim))
        centroids = centroids.reshape((-1, num_centroids, head_dim))
        max_idx = torch.empty((batch_size, num_tokens), dtype=torch.int32, device=data.device)
        cluster_cnt = torch.empty((batch_size, num_centroids), dtype=torch.int32, device=data.device)

        triton_assign(data, centroids, max_idx, cluster_cnt)
        max_cluster_size = max(int(cluster_cnt.max().item()), 1)
        clusters, cluster_size = triton_reverse_index(max_idx, num_centroids, max_cluster_size)
        del max_idx, cluster_cnt

        if compute_sigma:
            centroids, value_sum, sigma_squareds = triton_final_cluster_reduce(data, val, centroids, clusters, cluster_size, compute_sigma=True)
            return centroids, value_sum, clusters, cluster_size, sigma_squareds

        centroids, value_sum = triton_final_cluster_reduce(data, val, centroids, clusters, cluster_size, compute_sigma=False)
        return centroids, value_sum, clusters, cluster_size