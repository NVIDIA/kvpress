# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import DynamicCache

from kvpress import (
    AdaKVPress,
    ChunkKVPress,
    ChunkPress,
    ComposedPress,
    CriticalAdaKVPress,
    CriticalKVPress,
    DMSPress,
    EntropyGatedChunkKVPress,
    FastKVzipPress,
    KeyRerotationPress,
    KnormPress,
    KVComposePress,
    KVzipPress,
    MergingPress,
    ObservedAttentionPress,
    PerLayerCompressionPress,
    ScorerPress,
    SnapKVPress,
    ThinKPress,
)
from tests.default_presses import default_presses
from tests.fixtures import unit_test_model, unit_test_model_output_attention  # noqa: F401


def test_composed_press(unit_test_model):  # noqa: F811
    press1 = KnormPress(compression_ratio=0.5)
    press2 = ThinKPress(key_channel_compression_ratio=0.5, window_size=2)
    composed_press = ComposedPress([press1, press2])
    with composed_press(unit_test_model):
        input_ids = unit_test_model.dummy_inputs["input_ids"].to(unit_test_model.device)
        unit_test_model(input_ids, past_key_values=DynamicCache()).past_key_values


def test_chunk_press(unit_test_model):  # noqa: F811
    press = KnormPress(compression_ratio=0.5)
    for chunk_length in [2, 4, 8, 128]:
        composed_press = ChunkPress(press=press, chunk_length=chunk_length)
        with composed_press(unit_test_model):
            input_ids = torch.randint(0, 1024, (1, 256), device=unit_test_model.device)
            cache = DynamicCache()
            unit_test_model(input_ids, past_key_values=cache).past_key_values
            assert cache.get_seq_length() == 128


@pytest.mark.parametrize("seq_len, expected_kept", [(100, 50), (97, 48), (104, 52)])
def test_chunk_press_merges_short_final_chunk(seq_len, expected_kept):
    """A final chunk not longer than the scorer's window is merged into the previous chunk."""

    @dataclass
    class WindowedPress(ScorerPress):
        window_size: int = 8

        def score(self, module, hidden_states, keys, values, attentions, kwargs):
            assert hidden_states.shape[1] > self.window_size
            return torch.rand(keys.shape[:3])

    module = SimpleNamespace(head_dim=4)
    keys = torch.randn(1, 2, seq_len, 4)
    hidden_states = torch.randn(1, seq_len, 16)
    press = ChunkPress(press=WindowedPress(compression_ratio=0.5), chunk_length=32)
    compressed_keys, _ = press.compress(module, hidden_states, keys, keys.clone(), None, {})
    assert compressed_keys.shape[2] == expected_kept


@torch.no_grad()
def test_chunk_press_scores_chunks_at_their_own_positions(unit_test_model):  # noqa: F811
    """The tokens kept in a chunk must not depend on the tokens that follow that chunk."""
    torch.manual_seed(0)
    module = unit_test_model.model.layers[0].self_attn
    config, device, dtype = unit_test_model.config, unit_test_model.device, unit_test_model.dtype
    chunk_length, seq_len = 32, 128

    hidden_states = torch.randn(1, seq_len, config.hidden_size, device=device, dtype=dtype)
    keys = torch.randn(1, config.num_key_value_heads, seq_len, module.head_dim, device=device, dtype=dtype)
    values = torch.randn_like(keys)
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    cos, sin = unit_test_model.model.rotary_emb(hidden_states, position_ids)

    press = ChunkPress(press=SnapKVPress(compression_ratio=0.5, window_size=8), chunk_length=chunk_length)

    def first_chunk_keys(length):
        kwargs = {"position_embeddings": (cos[:, :length], sin[:, :length])}
        compressed_keys, _ = press.compress(
            module, hidden_states[:, :length], keys[:, :, :length], values[:, :, :length], None, kwargs
        )
        return compressed_keys[:, :, : chunk_length // 2]

    assert torch.equal(first_chunk_keys(chunk_length), first_chunk_keys(seq_len))


def test_chunkkv_press(unit_test_model):  # noqa: F811
    press = SnapKVPress(compression_ratio=0.5)
    for chunk_length in [2, 4, 8, 128]:
        composed_press = ChunkKVPress(press=press, chunk_length=chunk_length)
        with composed_press(unit_test_model):
            input_ids = torch.randint(0, 1024, (1, 256), device=unit_test_model.device)
            cache = DynamicCache()
            unit_test_model(input_ids, past_key_values=cache).past_key_values
            assert cache.get_seq_length() == 128


@pytest.mark.parametrize("press_dict", default_presses)
@pytest.mark.parametrize(
    "wrapper_press",
    [
        None,
        ComposedPress,
        KeyRerotationPress,
        AdaKVPress,
        ChunkPress,
        CriticalKVPress,
        CriticalAdaKVPress,
        DMSPress,
        MergingPress,
        EntropyGatedChunkKVPress,
    ],
)
def test_presses_run(unit_test_model, press_dict, wrapper_press):  # noqa: F811
    cls = press_dict["cls"]
    for kwargs in press_dict["kwargs"]:
        press = cls(**kwargs)
        if wrapper_press is not None:
            if hasattr(press, "post_init_from_model"):
                press.post_init_from_model(unit_test_model)
            if issubclass(wrapper_press, ComposedPress):
                if isinstance(press, (KVzipPress, FastKVzipPress, KVComposePress)):
                    # KVzipPress, FastKVzipPress and KVComposePress are currently not compatible with ComposedPress
                    return
                press = ComposedPress(presses=[press])
            elif not isinstance(press, ScorerPress):  # remaining wrapper presses only support ScorerPress
                return
            elif issubclass(
                wrapper_press,
                (
                    KeyRerotationPress,
                    AdaKVPress,
                    CriticalKVPress,
                    CriticalAdaKVPress,
                    MergingPress,
                    EntropyGatedChunkKVPress,
                ),
            ):
                press = wrapper_press(press=press)
            elif issubclass(wrapper_press, ChunkPress):
                press = ChunkPress(press=press, chunk_length=24)
            elif issubclass(wrapper_press, DMSPress):
                press = DMSPress(press=press, threshold=-0.5, sliding_window_size=32)

        # TODO: Handle post_init_from_model differently
        if hasattr(press, "post_init_from_model"):
            press.post_init_from_model(unit_test_model)
        with press(unit_test_model):
            input_ids = torch.randint(0, 1024, (1, 128), device=unit_test_model.device)
            unit_test_model(input_ids, past_key_values=DynamicCache()).past_key_values
        # Check that the press has a compression_ratio attribute
        assert hasattr(press, "compression_ratio")


@dataclass
class PostInitKnormPress(KnormPress):
    """KnormPress that can only score after post_init_from_model was called, like QFilterPress or KVzapPress."""

    initialized: bool = False

    def post_init_from_model(self, model):
        self.initialized = True

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        assert self.initialized, "post_init_from_model was not forwarded to the wrapped press"
        return super().score(module, hidden_states, keys, values, attentions, kwargs)


@pytest.mark.parametrize(
    "wrap",
    [
        lambda press, model: AdaKVPress(press=press),
        lambda press, model: ChunkPress(press=press, chunk_length=32),
        lambda press, model: CriticalKVPress(press=press),
        lambda press, model: CriticalAdaKVPress(press=press),
        lambda press, model: KeyRerotationPress(press=press),
        lambda press, model: PerLayerCompressionPress(
            press=press, compression_ratios=[0.5] * model.config.num_hidden_layers
        ),
    ],
    ids=["adakv", "chunk", "criticalkv", "critical_adakv", "key_rerotation", "per_layer"],
)
def test_wrapper_presses_forward_post_init_from_model(unit_test_model, wrap):  # noqa: F811
    press = wrap(PostInitKnormPress(compression_ratio=0.5), unit_test_model)
    with press(unit_test_model):
        input_ids = torch.randint(0, 1024, (1, 128), device=unit_test_model.device)
        unit_test_model(input_ids, past_key_values=DynamicCache())


def test_presses_run_observed_attention(unit_test_model_output_attention):  # noqa: F811
    for cls in [ObservedAttentionPress]:
        for compresion_ratio in [0.2, 0.8]:
            press = cls(compression_ratio=compresion_ratio)
            with press(unit_test_model_output_attention):
                input_ids = unit_test_model_output_attention.dummy_inputs["input_ids"].to(
                    unit_test_model_output_attention.device
                )
                unit_test_model_output_attention(input_ids, past_key_values=DynamicCache()).past_key_values


@dataclass
class StoreKnormPress(ScorerPress):
    def __post_init__(self):
        self.scores = []

    def score(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs,
    ) -> torch.Tensor:
        scores = -keys.norm(dim=-1)
        self.scores.append(scores)
        return scores


@torch.no_grad()
def test_presses_keep_highest_score(unit_test_model):  # noqa: F811
    """
    Test that kept keys are those with the highest score
    """
    for compresion_ratio in [0.0, 0.2, 0.4, 0.6, 0.8]:
        press = StoreKnormPress(compression_ratio=compresion_ratio)
        with press(unit_test_model):
            input_ids = torch.randint(0, 3_000, (5, 256), device=unit_test_model.device)
            past_key_values = unit_test_model(input_ids, past_key_values=DynamicCache()).past_key_values

        keys = [layer.keys for layer in past_key_values.layers]
        for scores, key in zip(press.scores, keys):
            max_scores = -key.norm(dim=-1)
            for batch_idx in range(scores.shape[0]):
                for head_idx in range(scores.shape[1]):
                    assert torch.allclose(
                        scores[batch_idx, head_idx].sort().values[-max_scores.shape[-1] :],
                        max_scores[batch_idx, head_idx].sort().values,
                    )
