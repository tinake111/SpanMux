# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PP slices of the exact workspace Qwen3-Omni benchmark towers.

The existing tower implementations remain unchanged. Only construction and
stage boundaries are overridden locally; all deepstack paths are retained.
"""

from __future__ import annotations

import copy
import logging
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F
from megatron.core.packed_seq_params import PackedSeqParams
from torch import nn
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    chunk_and_pad_features,
    get_audio_cu_seqlens,
    get_valid_indices,
)

from megatron.bridge.models.qwen_omni.modeling_qwen3_omni.megatron_encoders import (
    Qwen3OmniAudioEncoder,
    Qwen3OmniVisionEncoder,
)
from megatron.bridge.models.qwen_omni.modeling_qwen3_omni.thinker_model import flatten_audio_features


logger = logging.getLogger(__name__)


class VisionSlice(nn.Module):
    """Contiguous ViT layers; intermediate payload also carries earlier deepstacks."""

    def __init__(self, hf_config: Any, language_config: Any, groups: Any, *, rank: int, size: int) -> None:
        super().__init__()
        self.rank, self.size = rank, size
        self.width = hf_config.hidden_size
        self.output_width = hf_config.out_hidden_size
        self.merge = hf_config.spatial_merge_size**2
        start, stop = hf_config.depth * rank // size, hf_config.depth * (rank + 1) // size
        indexes = list(hf_config.deepstack_visual_indexes)
        self.previous_stacks = sum(index < start for index in indexes)
        self.total_stacks = len(indexes)
        local_config = copy.deepcopy(hf_config)
        local_config.depth = stop - start
        local_config.deepstack_visual_indexes = [index - start for index in indexes if start <= index < stop]
        self.local_stacks = len(local_config.deepstack_visual_indexes)
        local_groups = copy.copy(groups)
        local_groups.pp = groups.cp  # CP=1: a rank-local PP group for the local block.
        self.tower = Qwen3OmniVisionEncoder(local_config, language_config, local_groups)
        if rank != 0:
            del self.tower.patch_embed
            del self.tower.pos_embed
        if rank != size - 1:
            del self.tower.merger
        logger.info(
            "DIP vision pp=%d layers=[%d,%d) deepstack=%s", rank, start, stop, local_config.deepstack_visual_indexes
        )

    def payload_size(self, patches: int) -> int:
        """Number of BF16 values sent after this stage."""
        merged = patches // self.merge
        if self.rank == self.size - 1:
            return (self.total_stacks + 1) * merged * self.output_width
        return patches * self.width + (self.previous_stacks + self.local_stacks) * merged * self.output_width

    def forward(self, inputs: list[torch.Tensor], media: dict[str, Any]) -> torch.Tensor:
        """Run patch embedding only at stage 0 and final merger only at the end."""
        grid = media["image_grid_thw"]
        patches = int(grid.prod(-1).sum().item())
        merged = patches // self.merge
        previous = []
        if self.rank == 0:
            hidden = self.tower.patch_embed(media["pixel_values"])
            hidden = hidden + self.tower.fast_pos_embed_interpolate(grid)
            hidden = hidden[:, None]
        else:
            hidden_size = patches * self.width
            hidden = inputs[0][:hidden_size].view(patches, 1, self.width)
            if self.previous_stacks:
                previous = list(
                    inputs[0][hidden_size:].view(self.previous_stacks, merged, self.output_width).unbind(0)
                )
        rotary = self.tower.rot_pos_emb(grid).reshape(patches, 1, 1, -1).repeat(1, 1, 1, 2)
        packed = self.tower.build_packed_seq_params(grid)
        hidden, stacks = self.tower.decoder(
            hidden_states=hidden,
            attention_mask=None,
            rotary_pos_emb=rotary,
            packed_seq_params=packed,
        )
        stacks = previous + stacks
        if self.rank == self.size - 1:
            features = self.tower.merger(hidden)
            return torch.cat([features.flatten(), *(value.flatten() for value in stacks)])
        return torch.cat([hidden.flatten(), *(value.flatten() for value in stacks)])


class AudioSlice(nn.Module):
    """Whisper-style audio block slice with the original convolution and head."""

    def __init__(self, hf_config: Any, language_config: Any, groups: Any, *, rank: int, size: int) -> None:
        super().__init__()
        self.rank, self.size = rank, size
        self.width, self.output_width = hf_config.d_model, hf_config.output_dim
        start, stop = hf_config.encoder_layers * rank // size, hf_config.encoder_layers * (rank + 1) // size
        local_config = copy.deepcopy(hf_config)
        local_config.encoder_layers = stop - start
        local_config.num_hidden_layers = stop - start
        local_groups = copy.copy(groups)
        local_groups.pp = groups.cp
        self.tower = Qwen3OmniAudioEncoder(local_config, language_config, local_groups)
        if rank != 0:
            for name in ("conv2d1", "conv2d2", "conv2d3", "conv_out", "positional_embedding"):
                delattr(self.tower, name)
        if rank != size - 1:
            self.tower.decoder.final_layernorm = None
            del self.tower.proj1
            del self.tower.proj2
        logger.info("DIP audio pp=%d layers=[%d,%d)", rank, start, stop)

    def prepare(self, media: dict[str, Any]) -> dict[str, Any]:
        """Compute the original chunk/window layout once for this local stage."""
        flat = flatten_audio_features(
            media["input_features"],
            media.get("feature_attention_mask"),
            media["audio_feature_lengths"],
        )
        tower = self.tower
        padded, lengths = chunk_and_pad_features(flat, media["audio_feature_lengths"], tower.n_window)
        indices = get_valid_indices(lengths, tower.n_window)
        cu = get_audio_cu_seqlens(lengths, media["audio_feature_lengths"], tower.n_window_infer, tower.n_window)
        maximum = int((cu[1:] - cu[:-1]).max().item())
        packed = PackedSeqParams(
            qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=maximum, max_seqlen_kv=maximum
        )
        return {"padded": padded, "indices": indices, "packed": packed, "tokens": int(cu[-1].item())}

    def payload_size(self, prepared: dict[str, Any]) -> int:
        """Number of BF16 values sent after this stage."""
        return prepared["tokens"] * (self.output_width if self.rank == self.size - 1 else self.width)

    def forward(self, inputs: list[torch.Tensor], prepared: dict[str, Any]) -> torch.Tensor:
        """Apply the original audio operations on the assigned contiguous layers."""
        tower = self.tower
        if self.rank == 0:
            padded = prepared["padded"].unsqueeze(1).to(tower.conv2d1.weight.dtype)
            convolved = []
            for chunk in padded.split(tower.conv_chunksize, dim=0):
                chunk = F.gelu(tower.conv2d1(chunk))
                chunk = F.gelu(tower.conv2d2(chunk))
                convolved.append(F.gelu(tower.conv2d3(chunk)))
            embedded = torch.cat(convolved, dim=0)
            batch, channels, frequencies, length = embedded.shape
            embedded = tower.conv_out(
                embedded.permute(0, 3, 1, 2).contiguous().view(batch, length, channels * frequencies)
            )
            embedded = embedded + tower.positional_embedding[:length].unsqueeze(0).to(embedded.dtype)
            hidden = torch.index_select(embedded.reshape(-1, self.width), 0, prepared["indices"])
        else:
            hidden = inputs[0].view(-1, self.width)
        hidden = tower.decoder(
            hidden_states=hidden[:, None], attention_mask=None, packed_seq_params=prepared["packed"]
        )[:, 0]
        if self.rank == self.size - 1:
            hidden = tower.proj2(F.gelu(tower.proj1(hidden)))
        return hidden.flatten()


def install_model_slices(provider: Any) -> None:
    """Override this provider instance's constructor without changing library files."""
    original = provider.provide
    provider.add_encoder = False

    def provide(
        self: Any, pre_process: bool | None = None, post_process: bool | None = None, vp_stage: int | None = None
    ) -> Any:
        model = original(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
        groups = model.pg_collection
        if groups.cp.size() != 1:
            raise ValueError("DIP Omni currently requires CP=1")
        rank, size = groups.pp.rank(), groups.pp.size()
        model.dip_vision = VisionSlice(self.thinker_config.vision_config, self, groups, rank=rank, size=size)
        model.dip_audio = AudioSlice(self.thinker_config.audio_config, self, groups, rank=rank, size=size)
        return model

    provider.provide = MethodType(provide, provider)
