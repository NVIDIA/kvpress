# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn

from kvpress.presses.base_press import BasePress
from kvpress.presses.scorer_press import ScorerPress


@dataclass
class ChunkPress(BasePress):
    """
    ChunkPress: Uniform compression through independent chunk processing.

    This wrapper enhances any ScorerPress by applying compression independently
    to fixed-size chunks of the sequence. Unlike global compression methods that
    may concentrate selection in high-importance regions, ChunkPress ensures
    uniform compression across the entire context by processing each chunk separately.

    Based on FINCH (https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00716/125280).

    Parameters
    ----------
    press : ScorerPress
        The underlying scoring method to apply to each chunk independently.
    chunk_length : int, default=1024
        Length of each chunk for independent compression.
    """

    press: ScorerPress
    chunk_length: int = 1024

    def __post_init__(self):
        assert isinstance(self.press, ScorerPress), "ChunkPress requires a ScorerPress as input"

    def post_init_from_model(self, model):
        self.press.post_init_from_model(model)

    @property
    def compression_ratio(self):
        return self.press.compression_ratio

    @compression_ratio.setter
    def compression_ratio(self, value):
        self.press.compression_ratio = value

    def compress(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if self.press.compression_ratio == 0:
            return keys, values

        assert attentions is None, "ChunkPress does not support attentions."

        kv_len = keys.shape[2]
        # A scorer that observes the last `window_size` queries (e.g. SnapKVPress) needs more than
        # `window_size` tokens per chunk, so a shorter final chunk is merged into the previous one.
        min_chunk_length = getattr(self.press, "window_size", 0) + 1
        chunk_starts = list(range(0, kv_len, self.chunk_length))
        if len(chunk_starts) > 1 and kv_len - chunk_starts[-1] < min_chunk_length:
            chunk_starts.pop()

        indices = []
        for n, i in enumerate(chunk_starts):
            end = kv_len if n == len(chunk_starts) - 1 else i + self.chunk_length
            # Slice the rotary embeddings so that presses recomputing queries (e.g. SnapKVPress)
            # use the positions of the chunk and not the positions at the end of the full sequence
            chunk_kwargs = kwargs
            if kwargs.get("position_embeddings") is not None:
                cos, sin = kwargs["position_embeddings"]
                chunk_kwargs = {
                    **kwargs,
                    "position_embeddings": (cos[:, i:end], sin[:, i:end]),
                }
            chunk_scores = self.press.score(
                module,
                hidden_states[:, i:end],
                keys[:, :, i:end],
                values[:, :, i:end],
                attentions,
                chunk_kwargs,
            )
            chunk_length = end - i
            n_kept = max(1, int(chunk_length * (1 - self.press.compression_ratio)))
            chunk_indices = i + chunk_scores.topk(n_kept, dim=-1).indices
            indices.append(chunk_indices)

        indices = torch.cat(indices, dim=-1)
        indices = indices.unsqueeze(-1).expand(-1, -1, -1, module.head_dim)

        keys = keys.gather(2, indices).contiguous()
        values = values.gather(2, indices).contiguous()

        return keys, values
