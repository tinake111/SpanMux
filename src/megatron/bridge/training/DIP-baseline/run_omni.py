# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the workspace 3B/3B/9B model with locally overridden DIP construction/scheduling."""

from __future__ import annotations

import faulthandler
import importlib
import importlib.util
import logging
import os
import sys
from pathlib import Path

import torch
from omni_audit import ModalityAudit
from omni_model import install_model_slices
from omni_runtime import OmniSchedule


DIRECTORY = Path(__file__).resolve().parent
REPOSITORY = DIRECTORY.parents[4]
logger = logging.getLogger(__name__)


def main() -> None:
    """Preserve the workspace model/data/optimizer/MFU contract; change only DIP execution."""
    if os.environ.get("DIP_DEBUG") == "1":
        faulthandler.dump_traceback_later(120, repeat=True)
    path = REPOSITORY / "examples/models/qwen/qwen3_omni/compare_training.py"
    spec = importlib.util.spec_from_file_location("_dip_workspace_benchmark", path)
    benchmark = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = benchmark
    spec.loader.exec_module(benchmark)
    parser = benchmark.build_parser()
    parser.add_argument("--dip-max-inflight", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.mode != "native" or args.encoder_implementation != "megatron" or args.micro_batch_size != 1:
        raise ValueError("DIP uses the native TP/PP/DP topology with Megatron towers and MBS=1")
    if args.dip_max_inflight < 1:
        raise ValueError("DIP max_inflight must be positive")
    if args.model_size not in {"3b-3b-9b", "9b-9b-27b", "16b-16b-50b", "27b-27b-50b"} or args.seq_length not in {
        512,
        1024,
        2048,
        4096,
        8192,
    }:
        raise ValueError("DIP keeps the workspace model sizes and seq in {512, 1024, 2048, 4096, 8192}")
    output = Path(args.throughput_json).resolve()
    cfg = benchmark.build_config(args)
    layout = benchmark.parallel_layout(args, int(os.environ["WORLD_SIZE"]))
    layout.update(
        encoder_pp=args.language_pp, encoder_dp=layout["language_dp"], dip_max_inflight=args.dip_max_inflight
    )
    patches, frames = benchmark.media_shapes(cfg.dataset, args.hf_model)
    media = benchmark.media_per_sample(args)
    workload = benchmark.Workload(args.global_batch_size, args.seq_length, media, patches, media, frames)
    metadata = benchmark.run_metadata(args, layout, benchmark.parameter_counts(cfg.model))
    metadata["mode"] = "dip"
    metadata["execution"] = "vision PP pass + audio PP pass + language PP pass, FIFO ready queues, resident states"
    metadata["encoder_submicrobatch_size"] = 1
    metadata["label"] = (
        f"workspace mock image+audio workload; random initialization; recompute={args.recompute}"
    )
    install_model_slices(cfg.model)
    meter = benchmark.ThroughputMeter(
        warmup_iters=args.warmup_iters,
        measure_iters=args.train_iters - args.warmup_iters,
        workload=workload,
        results_path=str(output),
        metadata=metadata,
        flops_fn=benchmark.omni_flops_per_iteration,
        peak_tflops_per_gpu=benchmark.peak_tflops(torch.cuda.get_device_name(int(os.environ["LOCAL_RANK"]))),
        record_iterations=args.record_iterations,
    )
    train_module = importlib.import_module("megatron.bridge.training.train")
    original = train_module.get_forward_backward_func
    schedule = OmniSchedule(max_inflight=args.dip_max_inflight)
    train_module.get_forward_backward_func = lambda **kwargs: schedule
    try:
        benchmark.pretrain(cfg, benchmark.forward_step, callbacks=[meter, ModalityAudit(output)])
    finally:
        train_module.get_forward_backward_func = original


if __name__ == "__main__":
    main()
