# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A trainable fixed-resolution ViT/projector/causal-LM for matched experiments."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from schedule import Stage
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    """Explicit model and input dimensions, shared by all experiment modes."""

    vision_layers: int
    language_layers: int
    vision_hidden: int
    language_hidden: int
    heads: int
    image_size: int
    patch_size: int
    seq_length: int
    vocab_size: int

    def __post_init__(self) -> None:
        if any(value < 1 for value in self.__dict__.values()):
            raise ValueError("All model dimensions must be positive")
        if self.image_size % self.patch_size:
            raise ValueError("Image size must be divisible by patch size")
        if self.vision_hidden % self.heads or self.language_hidden % self.heads:
            raise ValueError("Hidden sizes must be divisible by attention heads")

    @property
    def patches(self) -> int:
        """Number of image patch tokens."""
        return (self.image_size // self.patch_size) ** 2


@dataclass
class Batch:
    """One LM microbatch and flattened images with unique (sample, token) slots.

    Each image is represented by one pooled/projected token. Labels are already
    next-token targets. A zero loss mask is allowed for individual microbatches.
    """

    tokens: torch.Tensor
    labels: torch.Tensor
    loss_mask: torch.Tensor
    images: torch.Tensor
    image_positions: torch.Tensor

    def validate(self, config: ModelConfig) -> None:
        """Validate mappings before any distributed work is posted."""
        batch_size = self.tokens.shape[0]
        if self.tokens.shape != (batch_size, config.seq_length):
            raise ValueError("Unexpected tokens shape")
        if self.labels.shape != self.tokens.shape or self.loss_mask.shape != self.tokens.shape:
            raise ValueError("Labels/mask must match tokens")
        if self.images.shape[1:] != (3, config.image_size, config.image_size):
            raise ValueError("Unexpected image dimensions")
        if self.image_positions.shape != (len(self.images), 2):
            raise ValueError("Each image requires exactly one (sample, token) position")
        if self.image_positions.dtype != torch.long:
            raise ValueError("Image positions must be integer indices")
        positions = self.image_positions.detach().cpu()
        if len(positions):
            if (
                (positions < 0).any()
                or (positions[:, 0] >= batch_size).any()
                or (positions[:, 1] >= config.seq_length).any()
            ):
                raise ValueError("Image position is out of bounds")
            if len(torch.unique(positions, dim=0)) != len(positions):
                raise ValueError("Image positions must be unique")
        if not torch.isfinite(self.loss_mask).all() or (self.loss_mask < 0).any():
            raise ValueError("Loss mask must be finite and nonnegative")
        for values in (self.tokens, self.labels):
            if values.dtype != torch.long or (values < 0).any() or (values >= config.vocab_size).any():
                raise ValueError("Tokens and labels must be in-vocabulary integer indices")

    def to(self, device: torch.device, dtype: torch.dtype) -> Batch:
        """Copy input tensors to the training device without altering token types."""
        return Batch(
            self.tokens.to(device),
            self.labels.to(device),
            self.loss_mask.to(device),
            self.images.to(device=device, dtype=dtype),
            self.image_positions.to(device),
        )


class Block(nn.Module):
    """Pre-norm attention/MLP transformer block with no dropout or batch coupling."""

    def __init__(self, hidden: int, *, heads: int, causal: bool) -> None:
        super().__init__()
        self.heads = heads
        self.causal = causal
        self.norm1 = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, hidden * 3)
        self.proj = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden * 4), nn.GELU(), nn.Linear(hidden * 4, hidden))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply attention along tokens, independently for each image or sample."""
        batch, tokens, width = hidden.shape
        qkv = self.qkv(self.norm1(hidden)).view(batch, tokens, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = F.scaled_dot_product_attention(query, key, value, is_causal=self.causal)
        hidden = hidden + self.proj(attention.transpose(1, 2).reshape(batch, tokens, width))
        return hidden + self.mlp(self.norm2(hidden))


class VisionInput(nn.Module):
    """Fixed-resolution patch embedding with learned patch positions."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, config.vision_hidden, config.patch_size, stride=config.patch_size)
        self.position = nn.Parameter(torch.zeros(1, config.patches, config.vision_hidden))
        nn.init.normal_(self.position, std=0.02)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Convert images to independent patch sequences."""
        return self.patch(images).flatten(2).transpose(1, 2) + self.position


class LanguageInput(nn.Module):
    """Text/position embedding and differentiable insertion of image features."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.tokens = nn.Embedding(config.vocab_size, config.language_hidden)
        self.positions = nn.Embedding(config.seq_length, config.language_hidden)

    def forward(self, batch: Batch, features: torch.Tensor) -> torch.Tensor:
        """Replace the designated token embeddings, retaining image order."""
        hidden = self.tokens(batch.tokens)
        if len(batch.image_positions):
            positions = batch.image_positions
            hidden = hidden.index_put((positions[:, 0], positions[:, 1]), features.squeeze(1))
        elif features.requires_grad:
            # Preserve the empty channel's autograd boundary for stock 1F1B.
            hidden = hidden + features.sum() * 0
        return hidden + self.positions(torch.arange(batch.tokens.shape[1], device=hidden.device))


class DenseVLM(nn.Module):
    """Canonical complete model used to initialize shards and check equivalence."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.vision_input = VisionInput(config)
        self.vision_layers = nn.ModuleDict(
            {
                str(i): Block(config.vision_hidden, heads=config.heads, causal=False)
                for i in range(config.vision_layers)
            }
        )
        self.vision_output = nn.Sequential(
            nn.LayerNorm(config.vision_hidden), nn.Linear(config.vision_hidden, config.language_hidden)
        )
        self.language_input = LanguageInput(config)
        self.language_layers = nn.ModuleDict(
            {
                str(i): Block(config.language_hidden, heads=config.heads, causal=True)
                for i in range(config.language_layers)
            }
        )
        self.language_output = nn.Sequential(
            nn.LayerNorm(config.language_hidden), nn.Linear(config.language_hidden, config.vocab_size)
        )

    def forward(self, batch: Batch) -> torch.Tensor:
        """Compute unnormalized masked next-token loss for a whole microbatch."""
        if len(batch.images):
            features = self.vision_input(batch.images)
            for block in self.vision_layers.values():
                features = block(features)
            features = self.vision_output(features.mean(dim=1, keepdim=True))
        else:
            features = batch.images.new_empty((0, 1, self.config.language_hidden))
        hidden = self.language_input(batch, features)
        for block in self.language_layers.values():
            hidden = block(hidden)
        return masked_loss(self.language_output(hidden), batch)


def masked_loss(logits: torch.Tensor, batch: Batch) -> torch.Tensor:
    """Sum useful-token loss; the executor divides by the global token count."""
    losses = F.cross_entropy(logits.float().flatten(0, 1), batch.labels.flatten(), reduction="none")
    return (losses * batch.loss_mask.flatten()).sum()


class StageModel(nn.Module):
    """One modality slice with canonical parameter names for shard verification."""

    def __init__(self, full: DenseVLM, stage: Stage) -> None:
        super().__init__()
        self.stage = stage
        modality = stage.modality
        if stage.first:
            self.add_module(f"{modality}_input", getattr(full, f"{modality}_input"))
        layers = getattr(full, f"{modality}_layers")
        self.add_module(
            f"{modality}_layers", nn.ModuleDict({str(i): layers[str(i)] for i in range(stage.start, stage.stop)})
        )
        if stage.last:
            self.add_module(f"{modality}_output", getattr(full, f"{modality}_output"))

    def forward(self, inputs: list[torch.Tensor], batch: Batch, image_slice: tuple[int, int]) -> torch.Tensor:
        """Run one image chunk or one complete LM microbatch through this slice."""
        stage = self.stage
        if stage.modality == "vision":
            if image_slice[0] == image_slice[1]:
                config = self.vision_input.position if stage.first else inputs[0]
                width = self.vision_output[-1].out_features if stage.last else config.shape[-1]
                tokens = 1 if stage.last else config.shape[1]
                output = batch.images.new_empty((0, tokens, width), requires_grad=True)
                return output + inputs[0].sum() * 0 if inputs else output
            hidden = self.vision_input(batch.images[slice(*image_slice)]) if stage.first else inputs[0]
            for block in self.vision_layers.values():
                hidden = block(hidden)
            if stage.last:
                hidden = self.vision_output(hidden.mean(dim=1, keepdim=True))
        else:
            if stage.first:
                features = (
                    torch.cat(inputs, dim=0)
                    if inputs
                    else batch.images.new_empty((0, 1, self.language_input.tokens.embedding_dim))
                )
                hidden = self.language_input(batch, features)
            else:
                hidden = inputs[0]
            for block in self.language_layers.values():
                hidden = block(hidden)
            if stage.last:
                hidden = masked_loss(self.language_output(hidden), batch)
        return hidden


def make_batches(
    config: ModelConfig, image_counts: tuple[int, ...], *, micro_batch_size: int, seed: int
) -> list[Batch]:
    """Create deterministic real tensors with varied masks and image positions."""
    generator = torch.Generator().manual_seed(seed)
    batches = []
    for mb, count in enumerate(image_counts):
        if count > micro_batch_size * config.seq_length:
            raise ValueError("More images than available token positions")
        tokens = torch.randint(config.vocab_size, (micro_batch_size, config.seq_length), generator=generator)
        labels = torch.randint(config.vocab_size, tokens.shape, generator=generator)
        slots = torch.randperm(tokens.numel(), generator=generator)[:count]
        positions = torch.stack((slots // config.seq_length, slots % config.seq_length), dim=1)
        mask = torch.ones_like(tokens, dtype=torch.float32)
        mask[:, : mb % max(1, config.seq_length // 2)] = 0
        images = torch.randn(count, 3, config.image_size, config.image_size, generator=generator)
        batch = Batch(tokens, labels, mask, images, positions)
        batch.validate(config)
        batches.append(batch)
    return batches
