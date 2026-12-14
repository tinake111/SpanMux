# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the *actual* MCore non-interleaved 1F1B scheduler on the matched model.

Imports are lazy so the DIP executor needs only torch. This is a standalone
adapter, with no global monkeypatch and no modifications to Bridge or MCore.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import torch
import torch.distributed as dist
from model import Batch, StageModel
from runtime import Pipeline, StepResult
from torch import nn


class _MCoreStage(nn.Module):
    def __init__(self, shard: StageModel, config: object, model_type: object) -> None:
        super().__init__()
        self.shard = shard
        self.config = config
        self.model_type = model_type
        self.input_tensor: torch.Tensor | None = None

    def set_input_tensor(self, values: list[torch.Tensor | None]) -> None:
        self.input_tensor = values[0]

    def forward(self, batch: Batch) -> torch.Tensor:
        values = [] if self.input_tensor is None else [self.input_tensor]
        return self.shard(values, batch, (0, len(batch.images)))


class Megatron1F1B:
    """MCore scheduler adapter for the mixed, one-modality-stage-per-rank layout.

    Uses variable-length 3D P2P payloads and MCore's stock warmup/1F1B/cooldown.
    Only the schedule/communication is Megatron; all comparison modes use the
    same PyTorch transformer kernels and model weights. TP/DP/CP are fixed to 1.
    """

    def __init__(self, pipeline: Pipeline) -> None:
        if pipeline.device.type != "cuda" or not dist.is_initialized():
            raise ValueError("The MCore baseline requires a distributed CUDA job")
        if len(pipeline.stages) != dist.get_world_size() or len(pipeline.shards) != 1:
            raise ValueError("MCore 1F1B requires the mixed one-stage-per-rank layout")
        from megatron.core import parallel_state
        from megatron.core.enums import ModelType
        from megatron.core.pipeline_parallel.schedules import forward_backward_pipelining_without_interleaving
        from megatron.core.transformer.transformer_config import TransformerConfig

        self.owns_parallel_state = not parallel_state.model_parallel_is_initialized()
        if self.owns_parallel_state:
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=dist.get_world_size(),
            )
        config = TransformerConfig(
            num_layers=pipeline.config.language_layers,
            hidden_size=pipeline.config.language_hidden,
            num_attention_heads=pipeline.config.heads,
            pipeline_model_parallel_size=dist.get_world_size(),
            pipeline_dtype=pipeline.dtype,
            params_dtype=pipeline.dtype,
            variable_seq_lengths=True,
            deallocate_pipeline_outputs=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )
        self.wrapper = _MCoreStage(next(iter(pipeline.shards.values())), config, ModelType.encoder_or_decoder)
        self.schedule = forward_backward_pipelining_without_interleaving
        self.pipeline = pipeline
        self.parallel_state = parallel_state

    def run(self, batches: list[Batch]) -> StepResult:
        """Accumulate gradients with the same global useful-token denominator."""
        denominator = sum(float(batch.loss_mask.sum().item()) for batch in batches)
        if denominator <= 0:
            raise ValueError("The global batch must contain useful loss tokens")

        def forward_step(
            iterator: Iterator[Batch], model: _MCoreStage
        ) -> tuple[torch.Tensor, Callable[[torch.Tensor], tuple[torch.Tensor, dict[str, torch.Tensor]]]]:
            batch = next(iterator)
            output = model(batch)

            def loss_function(value: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                # Stock MCore subsequently divides this scalar by microbatch count.
                return value * (len(batches) / denominator), {"loss_sum": value.detach().double()}

            return output, loss_function

        results = self.schedule(
            forward_step_func=forward_step,
            data_iterator=iter(batches),
            model=self.wrapper,
            num_microbatches=len(batches),
            seq_length=self.pipeline.config.seq_length,
            micro_batch_size=len(batches[0].tokens),
            forward_only=False,
        )
        loss = torch.zeros((), device=self.pipeline.device, dtype=torch.float64)
        for result in results:
            loss += result["loss_sum"]
        dist.all_reduce(loss)
        return StepResult(float(loss.item()) / denominator, 0, 0, [])

    def close(self) -> None:
        """Release MCore's model-parallel groups created by this adapter."""
        if self.owns_parallel_state:
            self.parallel_state.destroy_model_parallel()
