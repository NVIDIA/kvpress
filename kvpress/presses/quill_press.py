# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import dataclass, field

import torch
from torch import nn

from kvpress.presses.scorer_press import ScorerPress
from kvpress.utils import get_prerope_query_states


def _rope_rotations(cos: torch.Tensor, sin: torch.Tensor, head_dim: int) -> torch.Tensor:
    """RoPE as explicit (positions, head_dim, head_dim) rotation matrices."""
    rotary_dim = cos.shape[-1]
    half = rotary_dim // 2
    rotations = torch.eye(head_dim, device=cos.device, dtype=cos.dtype).expand(cos.shape[0], -1, -1).clone()
    rotate_half = torch.zeros(rotary_dim, rotary_dim, device=cos.device, dtype=cos.dtype)
    rotate_half[half:, :half] = torch.eye(half, device=cos.device, dtype=cos.dtype)
    rotate_half[:half, half:] = -torch.eye(half, device=cos.device, dtype=cos.dtype)
    identity = torch.eye(rotary_dim, device=cos.device, dtype=cos.dtype)
    rotations[:, :rotary_dim, :rotary_dim] = cos.unsqueeze(1) * identity + sin.unsqueeze(1) * rotate_half
    return rotations


def _cholesky(matrix: torch.Tensor) -> torch.Tensor:
    """Cholesky factor with diagonal jitter, falling back to float64 on CPU."""
    matrix = 0.5 * (matrix + matrix.transpose(-2, -1))
    identity = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    scale = torch.diagonal(matrix, dim1=-2, dim2=-1).abs().amax(-1)[..., None, None].clamp_min(1e-12)
    for jitter in (0.0, 1e-4, 1e-3, 1e-2, 1e-1):
        result = torch.linalg.cholesky_ex(matrix + scale * jitter * identity)
        if not (result.info != 0).any() and torch.isfinite(result.L).all():
            return result.L
    matrix64, identity64, scale64 = matrix.double().cpu(), identity.double().cpu(), scale.double().cpu()
    for jitter in (1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0):
        result = torch.linalg.cholesky_ex(matrix64 + scale64 * jitter * identity64)
        if not (result.info != 0).any() and torch.isfinite(result.L).all():
            return result.L.to(device=matrix.device, dtype=matrix.dtype)
    raise RuntimeError("Cholesky factorization failed")


@dataclass
class QuillPress(ScorerPress):
    """
    QUILL: query-induced readout leverage for KV cache eviction.

    Each KV pair (k, v) is mapped to a random feature that approximates the product of
    a Gaussian key kernel, whose metric is the covariance of upcoming queries, and the
    linear value kernel. Pairs are ranked by their ridge leverage in this feature space,
    i.e. by how much of the attention readout they carry that the other pairs cannot
    reproduce. Query statistics come from the prompt queries rotated by the average
    RoPE of the next `n_future_positions` positions. The kernel bandwidth of each head
    is set from its spread S_h = tr(Sigma_q Sigma_k) / d, and scores are multiplied by
    S_h / geomean(S), which leaves the order within a head unchanged and makes scores
    comparable across heads. Use `AdaKVPress(QuillPress())` for head-adaptive budgets.

    Based on QUILL (https://arxiv.org/abs/2612.08713). A faster variant with features in
    bf16 under `torch.compile`, and eviction during chunked prefill, are available at
    https://github.com/nguyenngocbaocmt02/QUILL.

    Parameters
    ----------
    compression_ratio : float, default=0.0
        Fraction of key-value pairs to remove during compression.
    n_features : int, default=256
        Number of random features.
    ridge : float, default=0.05
        Ridge as a fraction of the mean squared feature norm.
    bandwidth_scale : float, default=0.05
        Kernel bandwidth is clamp(bandwidth_scale * S_h, min_bandwidth, max_bandwidth).
    min_bandwidth : float, default=0.03
    max_bandwidth : float, default=0.6
    n_sink : int, default=32
        Number of initial tokens that are always kept.
    n_future_positions : int, default=512
        Number of upcoming positions over which RoPE is averaged.
    epsilon : float, default=1e-5
        Relative diagonal regularization of the query metric.
    seed : int, default=0
        Seed of the random feature bases.
    """

    compression_ratio: float = 0.0
    n_features: int = 256
    ridge: float = 0.05
    bandwidth_scale: float = 0.05
    min_bandwidth: float = 0.03
    max_bandwidth: float = 0.6
    n_sink: int = 32
    n_future_positions: int = 512
    epsilon: float = 1e-5
    seed: int = 0
    _bases: dict = field(default_factory=dict, init=False, repr=False)

    def _get_bases(self, layer_idx: int, n_heads: int, key_dim: int, value_dim: int, dtype, device):
        """Random bases, stored in the cache dtype as in the reference implementation."""
        cache_key = (layer_idx, n_heads, key_dim, value_dim, dtype, device)
        if cache_key not in self._bases:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.seed * 100003 + layer_idx * 1009)
            key_basis = torch.randn(n_heads, self.n_features, key_dim, generator=generator)
            phase = torch.rand(n_heads, self.n_features, generator=generator) * (2 * math.pi)
            generator.manual_seed(self.seed * 100003 + layer_idx * 1009 + 501)
            value_basis = torch.randint(0, 2, (n_heads, self.n_features, value_dim), generator=generator) * 2.0 - 1
            bases = (key_basis, phase, value_basis)
            self._bases[cache_key] = tuple(t.to(device=device, dtype=dtype).float() for t in bases)
        return self._bases[cache_key]

    def _query_covariance(self, module: nn.Module, hidden_states: torch.Tensor, next_position: int):
        """Covariance of the prompt queries under the average RoPE of upcoming positions."""
        bsz, q_len, _ = hidden_states.shape
        n_kv_heads = module.config.num_key_value_heads
        n_groups = module.config.num_attention_heads // n_kv_heads
        head_dim = module.head_dim

        positions = torch.arange(next_position, next_position + self.n_future_positions, device=hidden_states.device)
        cos, sin = module.rotary_emb(hidden_states.float()[:, :1], positions.unsqueeze(0))
        average_rotation = _rope_rotations(cos[0].float(), sin[0].float(), head_dim).mean(dim=0)

        queries = get_prerope_query_states(module, hidden_states).float() @ average_rotation.T
        queries = queries.view(bsz, n_kv_heads, n_groups, q_len, head_dim).mean(dim=2)
        queries = queries - queries.mean(dim=2, keepdim=True)
        return queries.transpose(-2, -1) @ queries / q_len

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        bsz, n_heads, k_len, head_dim = keys.shape
        n_sink = min(self.n_sink, k_len)
        active_keys = keys[:, :, n_sink:].float()
        active_values = values[:, :, n_sink:].float()
        n_active = active_keys.shape[2]
        if n_active == 0:
            return torch.ones(bsz, n_heads, k_len, device=keys.device, dtype=torch.float32)

        # Query metric and per-head spread
        next_position = int(kwargs["cache_position"][-1]) + 1
        query_covariance = self._query_covariance(module, hidden_states, next_position)
        centered_keys = active_keys - active_keys.mean(dim=2, keepdim=True)
        key_covariance = centered_keys.transpose(-2, -1) @ centered_keys / n_active
        spread = torch.einsum("bhde,bhed->bh", query_covariance / head_dim, key_covariance).clamp_min(1e-9)
        bandwidth = (self.bandwidth_scale * spread).clamp(self.min_bandwidth, self.max_bandwidth)

        metric = query_covariance * bandwidth[..., None, None]
        diagonal_mean = torch.diagonal(metric, dim1=-2, dim2=-1).mean(-1)[..., None, None].clamp_min(1e-12)
        identity = torch.eye(head_dim, device=keys.device)
        metric_root = _cholesky((metric + self.epsilon * diagonal_mean * identity) / head_dim)

        # Joint random features of the key and value kernels
        key_basis, phase, value_basis = self._get_bases(
            module.layer_idx, n_heads, head_dim, values.shape[-1], keys.dtype, keys.device
        )
        projected_keys = torch.einsum("bhtd,hfd->bhtf", active_keys @ metric_root, key_basis) + phase[:, None]
        projected_values = torch.einsum("bhtd,hfd->bhtf", active_values, value_basis)
        features = math.sqrt(2 / self.n_features) * torch.cos(projected_keys) * projected_values

        # Ridge leverage
        gram = features.transpose(-2, -1) @ features
        ridge = self.ridge * features.pow(2).sum(dim=(-2, -1)) / n_active
        identity = torch.eye(self.n_features, device=keys.device)
        inverse = torch.cholesky_inverse(_cholesky(gram + ridge[..., None, None] * identity))
        scores = ((features @ inverse) * features).sum(-1).to(values.dtype)

        # Keep sink tokens, then calibrate across heads
        if n_sink > 0:
            sink_scores = scores.amax(dim=-1, keepdim=True).expand(-1, -1, n_sink) + 1
            scores = torch.cat([sink_scores, scores], dim=-1)
        log_spread = spread.log()
        return scores.float() * (log_spread - log_spread.mean(dim=-1, keepdim=True)).exp()[..., None]
