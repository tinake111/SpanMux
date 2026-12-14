# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone DIP experiment: all implementation and artifacts stay in this directory."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import statistics
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from megatron_adapter import Megatron1F1B
from model import DenseVLM, ModelConfig, make_batches
from runtime import Pipeline, StepResult, tune_vision_batch_size, verify_step
from schedule import build_plan, make_stages


logger = logging.getLogger(__name__)
DIRECTORY = Path(__file__).resolve().parent


def _local_output(value: str) -> Path:
    path = Path(value)
    path = (DIRECTORY / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(DIRECTORY):
        raise ValueError("Experiment artifacts must stay inside DIP-baseline")
    return path


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reduce_max(value: float, device: torch.device) -> float:
    tensor = torch.tensor(value, device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return float(tensor.item())


def _write(path: Path, result: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


def _run_mode(args: argparse.Namespace, mode: str, config: ModelConfig, device: torch.device) -> dict[str, object]:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    rank = dist.get_rank() if dist.is_initialized() else 0
    pp_size = dist.get_world_size() if dist.is_initialized() else 1
    separated = mode in ("separated", "dip")
    stages = make_stages(
        pp_size=pp_size,
        vision_layers=config.vision_layers,
        language_layers=config.language_layers,
        separated=separated,
        vision_ranks=args.vision_ranks,
    )
    torch.manual_seed(args.seed)
    full = DenseVLM(config)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    pipeline = Pipeline(full, stages, device=device, dtype=dtype)
    del full
    adapter = Megatron1F1B(pipeline) if mode == "megatron" else None
    counts_pattern = tuple(int(value) for value in args.image_counts.split(","))
    counts = tuple(counts_pattern[i % len(counts_pattern)] for i in range(args.microbatches))
    host_batches = make_batches(config, counts, micro_batch_size=args.micro_batch_size, seed=args.seed + 1)
    batches = [batch.to(device, dtype) for batch in host_batches]
    denominator = sum(float(batch.loss_mask.sum().item()) for batch in host_batches)
    chunk_size = args.vision_batch_size if mode == "dip" else None
    profiling = None
    if mode == "dip" and args.tune:
        candidates = tuple(int(value) for value in args.tune_candidates.split(","))
        profiling = tune_vision_batch_size(pipeline, candidates, repeats=5, efficiency=0.95)
        chunk_size = int(profiling["selected"])
        if rank == 0:
            logger.info("Vision chunk calibration: %s", profiling)
    stage_seconds = None
    if args.stage_times:
        raw = json.loads(Path(args.stage_times).read_text())
        stage_seconds = {int(key): float(value) for key, value in raw.items()}

    def execute(*, trace: bool = False) -> StepResult:
        # Rebuild each iteration: current metadata determines the number of
        # sub-microbatches. Planning cost is included in measured step time.
        if adapter is not None:
            return adapter.run(batches)
        plan = build_plan(
            stages,
            counts,
            vision_batch_size=chunk_size,
            max_inflight=args.max_inflight,
            stage_seconds=stage_seconds,
            standard_1f1b=mode == "mixed",
        )
        return pipeline.run(plan, batches, trace=trace)

    try:
        if args.verify_only:
            result = execute(trace=args.trace)
            errors = verify_step(pipeline, batches, seed=args.seed, atol=args.atol, rtol=args.rtol)
            torch.testing.assert_close(
                torch.tensor(result.loss),
                torch.tensor(errors["reference_loss"]),
                atol=args.atol,
                rtol=args.rtol,
            )
            errors["max_gradient_absolute_error"] = _reduce_max(errors["max_gradient_absolute_error"], device)
            output = {"mode": mode, "verified": True, "loss": result.loss, **errors}
            if args.trace:
                _write(_local_output(args.output).parent / f"{mode}_trace_rank{rank}.json", result.trace)
            if rank == 0:
                logger.info("GPU correctness passed: %s", output)
            return output

        optimizer = torch.optim.AdamW(pipeline.parameters(), lr=args.lr, weight_decay=0.01)
        records = []
        peak_graphs = 0
        peak_pending = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for iteration in range(args.warmup + args.steps * args.repeats):
            # Rotate image counts to exercise metadata changes between steps
            # while keeping the global amount of useful work unchanged.
            shift = iteration % len(counts)
            current = host_batches[shift:] + host_batches[:shift]
            counts = tuple(len(batch.images) for batch in current)
            batches = [batch.to(device, dtype) for batch in current]
            if dist.is_initialized():
                dist.barrier()
            _synchronize(device)
            started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            result = execute()
            optimizer.step()
            _synchronize(device)
            seconds = _reduce_max(perf_counter() - started, device)
            peak_graphs = max(peak_graphs, result.peak_live_graphs)
            peak_pending = max(peak_pending, result.peak_pending_send_bytes)
            if iteration >= args.warmup:
                records.append({"step_seconds": seconds, "loss": result.loss})
            if rank == 0 and (iteration == 0 or iteration == args.warmup or (iteration + 1) % 10 == 0):
                logger.info("%s iteration=%d loss=%.6f slowest_step=%.4fs", mode, iteration, result.loss, seconds)
        allocated = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
        local_memory = {
            "rank": rank,
            "peak_allocated_bytes": allocated,
            "peak_reserved_bytes": reserved,
            "peak_live_graphs": peak_graphs,
            "peak_pending_send_bytes": peak_pending,
        }
        memory = [None] * pp_size
        if dist.is_initialized():
            dist.all_gather_object(memory, local_memory)
        else:
            memory = [local_memory]
        windows = [records[i * args.steps : (i + 1) * args.steps] for i in range(args.repeats)]
        means = [statistics.mean(item["step_seconds"] for item in window) for window in windows]
        seconds = statistics.mean(means)
        return {
            "mode": mode,
            "verified": False,
            "mean_step_seconds": seconds,
            "repeat_mean_seconds": means,
            "useful_tokens_per_second": denominator / seconds,
            "images_per_second": sum(counts) / seconds,
            "images_per_step": sum(counts),
            "useful_tokens_per_step": denominator,
            "vision_batch_size": chunk_size,
            "calibration": profiling,
            "memory": memory,
            "steps": records,
        }
    finally:
        if adapter is not None:
            adapter.close()
        pipeline.transport.close()


def main() -> None:
    """Launch one or all matched pipeline experiments under torch.distributed.run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mixed", "separated", "dip", "megatron", "all"), default="dip")
    parser.add_argument("--include-megatron", action="store_true", help="Include actual MCore 1F1B in --mode all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--vision-layers", type=int, default=4)
    parser.add_argument("--language-layers", type=int, default=4)
    parser.add_argument("--vision-hidden", type=int, default=128)
    parser.add_argument("--language-hidden", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--seq-length", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--vision-ranks", type=int, default=1, help="Mixed/MCore ranks assigned to vision")
    parser.add_argument(
        "--image-counts", default="0,4,1,7", help="Flattened image counts, repeated to fill microbatches"
    )
    parser.add_argument("--microbatches", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--vision-batch-size", type=int, default=4)
    parser.add_argument("--max-inflight", type=int, default=4)
    parser.add_argument("--stage-times", help="Optional JSON mapping stage indices to profiled forward seconds")
    parser.add_argument("--tune", action="store_true", help="Offline visual chunk throughput sweep")
    parser.add_argument("--tune-candidates", default="1,2,4,8,16")
    parser.add_argument(
        "--verify-only", action="store_true", help="Check loss, gradients and one SGD update, then exit"
    )
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--rtol", type=float, default=2e-4)
    parser.add_argument("--trace", action="store_true", help="Write per-rank traces during correctness checking")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", default="artifacts/results.json")
    args = parser.parse_args()
    if (
        min(
            args.microbatches,
            args.micro_batch_size,
            args.steps,
            args.repeats,
            args.max_inflight,
            args.vision_batch_size,
        )
        < 1
        or args.warmup < 0
    ):
        parser.error("Counts, sizes and steps must be positive; warmup must be nonnegative")
    output = _local_output(args.output)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required: submit the provided Slurm job on GPU nodes")
        torch.cuda.set_device(device)
        # Reduce FP32 comparison noise and match math policy across all schedules.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    initialized = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if initialized:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=5))
    rank = dist.get_rank() if initialized else 0
    pp_size = dist.get_world_size() if initialized else 1
    config = ModelConfig(
        args.vision_layers,
        args.language_layers,
        args.vision_hidden,
        args.language_hidden,
        args.heads,
        args.image_size,
        args.patch_size,
        args.seq_length,
        args.vocab_size,
    )
    modes = ["mixed", "separated", "dip"] if args.mode == "all" else [args.mode]
    if args.mode == "all" and args.include_megatron:
        modes.append("megatron")
    try:
        results = [_run_mode(args, mode, config, device) for mode in modes]
        report = {
            "model": asdict(config),
            "arguments": vars(args),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "pp_size": pp_size,
            "tp_size": 1,
            "dp_size": 1,
            "cp_size": 1,
            "scope": "Standalone trainable ViT + dense LM; synthetic tensors; no pretrained-model claim",
            "results": results,
        }
        if rank == 0:
            _write(output, report)
            logger.info("Saved %s", output)
            if not args.verify_only:
                for result in results:
                    logger.info(
                        "%s mean %.6fs, %.1f useful tokens/s",
                        result["mode"],
                        result["mean_step_seconds"],
                        result["useful_tokens_per_second"],
                    )
                lines = [
                    "# GPU pipeline comparison",
                    "",
                    "Matched standalone ViT + dense LM, synthetic inputs.",
                    "",
                    "| Mode | Mean step (s) | Useful tokens/s | Images/s | Throughput vs MCore |",
                    "|---|---:|---:|---:|---:|",
                ]
                baseline = next((row for row in results if row["mode"] == "megatron"), None)
                for row in results:
                    gain = (
                        f"{(baseline['mean_step_seconds'] / row['mean_step_seconds'] - 1) * 100:+.1f}%"
                        if baseline
                        else "n/a"
                    )
                    lines.append(
                        f"| {row['mode']} | {row['mean_step_seconds']:.6f} | {row['useful_tokens_per_second']:.1f} "
                        f"| {row['images_per_second']:.1f} | {gain} |"
                    )
                output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    finally:
        if initialized:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
