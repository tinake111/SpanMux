# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that every local modality slice receives gradients and updates weights."""

import json
import logging
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core.utils import unwrap_model

from megatron.bridge.training.callbacks import Callback, CallbackContext


logger = logging.getLogger(__name__)


class ModalityAudit(Callback):
    """Record small matrix samples during warmup, outside the throughput window."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.parameters = {}
        self.before = {}
        self.grad_max = {}
        self.inventory = {}

    def on_train_start(self, context: CallbackContext) -> None:
        """Select matrix weights in the first local layer of each modality."""
        raw = unwrap_model(context.model[0])
        modules = {
            "vision": raw.dip_vision.tower.decoder,
            "audio": raw.dip_audio.tower.decoder,
            "language": raw.thinker.language_model.decoder,
        }
        for name, decoder in modules.items():
            self.inventory[name] = len(decoder.layers)
            parameter = next(value for value in decoder.layers[0].parameters() if value.ndim == 2)
            self.parameters[name] = parameter
            self.before[name] = parameter.detach().flatten()[:4096].clone()

    def on_train_step_end(self, context: CallbackContext) -> None:
        """Check gradients during the first warmup step only."""
        if self.grad_max:
            return
        for name, parameter in self.parameters.items():
            gradient = getattr(parameter, "main_grad", None)
            if gradient is None:
                gradient = parameter.grad
            if gradient is None:
                raise RuntimeError(f"DIP {name} has no weight gradient")
            maximum = float(gradient.detach().flatten()[:4096].float().abs().max().item())
            if not maximum > 0:
                raise RuntimeError(f"DIP {name} matrix sample has zero/nonfinite gradients")
            self.grad_max[name] = maximum

    def on_train_end(self, context: CallbackContext) -> None:
        """Require actual BF16 parameter changes and append the audit to the raw report."""
        changed = {
            name: bool(torch.any(parameter.detach().flatten()[:4096] != self.before[name]).item())
            for name, parameter in self.parameters.items()
        }
        if not all(changed.values()):
            raise RuntimeError(f"DIP modality weight did not update: {changed}")
        raw = unwrap_model(context.model[0])
        record = {
            "rank": dist.get_rank(),
            "pp_rank": raw.pg_collection.pp.rank(),
            "local_layer_counts": self.inventory,
            "sample_gradient_abs_max": self.grad_max,
            "sample_weights_changed": changed,
        }
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, record)
        if dist.get_rank() == 0:
            result = json.loads(self.path.read_text())
            result["modality_audit"] = gathered
            result["all_modality_slices_updated"] = True
            self.path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            logger.info("DIP modality gradient/update audit passed on all %d ranks", len(gathered))
