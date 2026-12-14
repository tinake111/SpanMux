# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execute independent per-rank action lists with explicit autograd boundaries."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from time import perf_counter

import torch
import torch.distributed as dist
from model import Batch, DenseVLM, ModelConfig, StageModel
from schedule import Edge, Plan, Stage, Task
from torch import nn


logger = logging.getLogger(__name__)


class Transport:
    """Dedicated FIFO channels for every logical stage edge and direction.

    Separate communicators avoid ambiguous matching when PP=2: vision forward,
    language forward, feature return, and their gradients share the same peers.
    Tensors and asynchronous send handles remain alive until completion.
    """

    def __init__(self, stages: tuple[Stage, ...], device: torch.device) -> None:
        self.stages = stages
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.groups: dict[tuple[int, int], dist.ProcessGroup] = {}
        self.pending: list[tuple[dist.Work, torch.Tensor]] = []
        self.mailbox: dict[tuple[Task, Task], torch.Tensor] = {}
        self.peak_pending_bytes = 0
        self.debug = os.environ.get("DIP_DEBUG", "0") == "1"
        for source, target in zip(stages, stages[1:]):
            if source.rank == target.rank:
                continue
            for a, b in ((source, target), (target, source)):
                # All world ranks construct all channels in the same order.
                group = dist.new_group(sorted((a.rank, b.rank)))
                self.groups[a.index, b.index] = group
                if self.rank in (a.rank, b.rank):
                    # NCCL uses a distinct lazy communicator for point-to-point
                    # operations: a collective warmup does NOT initialize it.
                    # Warm both endpoints in global order before rank-local
                    # schedules can encounter different channels concurrently.
                    warmup = torch.zeros(1, device=device)
                    if self.rank == a.rank:
                        dist.isend(warmup, dst=b.rank, group=group).wait()
                    else:
                        dist.irecv(warmup, src=a.rank, group=group).wait()

    def _reap(self) -> None:
        self.pending = [(work, value) for work, value in self.pending if not work.is_completed()]

    def send(self, source: Task, *, target: Task, value: torch.Tensor) -> None:
        """Publish a detached tensor, preserving its storage until transfer ends."""
        self._reap()
        value = value.detach().contiguous()
        destination = self.stages[target.stage].rank
        if self.debug:
            logger.info("rank=%s send %s -> %s", self.rank, source, target)
        if destination == self.rank:
            self.mailbox[source, target] = value
        else:
            group = self.groups[source.stage, target.stage]
            self.pending.append((dist.isend(value, dst=destination, group=group), value))
        pending_bytes = sum(value.numel() * value.element_size() for _, value in self.pending)
        self.peak_pending_bytes = max(self.peak_pending_bytes, pending_bytes)

    def receive(
        self, source: Task, *, target: Task, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Wait only for the tensor needed by the current action."""
        sender = self.stages[source.stage].rank
        if self.debug:
            logger.info("rank=%s receive %s -> %s", self.rank, source, target)
        if sender == self.rank:
            return self.mailbox.pop((source, target))
        value = torch.empty(shape, device=device, dtype=dtype)
        dist.irecv(value, src=sender, group=self.groups[source.stage, target.stage]).wait()
        return value

    def finish(self) -> None:
        """Drain asynchronous work at the optimizer boundary."""
        for work, _ in self.pending:
            work.wait()
        self.pending.clear()
        if self.mailbox:
            raise RuntimeError("Unconsumed local messages at the end of the iteration")

    def close(self) -> None:
        """Destroy only the channels owned by this executor."""
        self.finish()
        for group in self.groups.values():
            if group != dist.GroupMember.NON_GROUP_MEMBER:
                dist.destroy_process_group(group)


@dataclass
class StepResult:
    """Detached global loss and local execution statistics."""

    loss: float
    peak_live_graphs: int
    peak_pending_send_bytes: int
    trace: list[dict[str, object]]


class Pipeline(nn.Module):
    """Local model shards and an explicit distributed forward/backward executor.

    The standalone prototype intentionally supports PP with TP=DP=CP=1 only.
    Standard PyTorch optimizers operate on these shards after all tasks finish.
    It does not silently replace Bridge's DDP/optimizer/finalize-grad machinery.
    """

    def __init__(self, full: DenseVLM, stages: tuple[Stage, ...], *, device: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.config = full.config
        self.stages = stages
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.device = device
        self.dtype = dtype
        self.shards = nn.ModuleDict(
            {str(stage.index): StageModel(full, stage) for stage in stages if stage.rank == self.rank}
        ).to(device=device, dtype=dtype)
        self.transport = Transport(stages, device)

    def canonical_parameters(self) -> dict[str, nn.Parameter]:
        """Expose shard parameters under the complete model's canonical names."""
        result = {}
        for shard in self.shards.values():
            result.update(shard.named_parameters())
        return result

    def output_shape(self, task: Task, plan: Plan, batches: list[Batch]) -> tuple[int, ...]:
        """Infer communication shapes from shared metadata without shape messages."""
        stage = self.stages[task.stage]
        if stage.modality == "vision":
            start, stop = plan.parts[task.microbatch][task.part]
            return (
                (stop - start, 1, self.config.language_hidden)
                if stage.last
                else (stop - start, self.config.patches, self.config.vision_hidden)
            )
        if stage.last:
            return ()
        return (len(batches[task.microbatch].tokens), self.config.seq_length, self.config.language_hidden)

    def run(self, plan: Plan, batches: list[Batch], *, trace: bool = False) -> StepResult:
        """Accumulate one globally token-normalized training step's gradients.

        All ranks must receive the same metadata/plan. Inputs are detached at
        *every* stage boundary, including local ones; explicit backward sends
        exactly one gradient for every forward edge, including tail chunks.
        """
        if plan.stages != self.stages or len(batches) != len(plan.parts):
            raise ValueError("Plan/model/batch metadata mismatch")
        denominator = sum(float(batch.loss_mask.sum().item()) for batch in batches)
        if denominator <= 0:
            raise ValueError("The global batch must contain useful loss tokens")
        incoming: dict[Task, list[Edge]] = {}
        outgoing: dict[Task, list[Edge]] = {}
        for edge in plan.edges:
            incoming.setdefault(edge.target, []).append(edge)
            outgoing.setdefault(edge.source, []).append(edge)
        for edges in incoming.values():
            edges.sort(key=lambda edge: edge.slot)
        records: dict[Task, tuple[list[torch.Tensor], torch.Tensor]] = {}
        loss = torch.zeros((), device=self.device, dtype=torch.float64)
        peak_graphs = 0
        timeline = []
        self.transport.peak_pending_bytes = 0
        origin = perf_counter()
        for task in plan.actions[self.rank]:
            if self.transport.debug:
                logger.info("rank=%s task begin %s", self.rank, task)
            stage = self.stages[task.stage]
            start_event = end_event = None
            started = perf_counter()
            if trace and self.device.type == "cuda":
                start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start_event.record()
            if not task.backward:
                inputs = [
                    self.transport.receive(
                        edge.source,
                        target=task,
                        shape=self.output_shape(edge.source, plan, batches),
                        device=self.device,
                        dtype=self.dtype,
                    )
                    .detach()
                    .requires_grad_(True)
                    for edge in incoming.get(task, [])
                ]
                image_slice = plan.parts[task.microbatch][task.part] if stage.modality == "vision" else (0, 0)
                output = self.shards[str(task.stage)](inputs, batches[task.microbatch], image_slice)
                if stage.modality == "language" and stage.last:
                    loss += output.detach().double()
                    output = output / denominator
                records[task] = inputs, output
                peak_graphs = max(peak_graphs, len(records))
                for edge in outgoing.get(task, []):
                    self.transport.send(task, target=edge.target, value=output)
            else:
                forward = task.reverse()
                inputs, output = records.pop(forward)
                successors = outgoing.get(forward, [])
                if successors:
                    if len(successors) != 1:
                        raise RuntimeError("A stage output must have exactly one consumer")
                    gradient = self.transport.receive(
                        successors[0].target.reverse(),
                        target=task,
                        shape=self.output_shape(forward, plan, batches),
                        device=self.device,
                        dtype=self.dtype,
                    )
                    torch.autograd.backward(output, gradient)
                else:
                    output.backward()
                for edge in incoming.get(forward, []):
                    gradient = inputs[edge.slot].grad
                    if gradient is None:
                        raise RuntimeError(f"Missing input gradient for {forward}, slot {edge.slot}")
                    self.transport.send(task, target=edge.source.reverse(), value=gradient)
            if trace:
                if end_event is not None:
                    end_event.record()
                timeline.append(
                    {
                        "task": task,
                        "modality": stage.modality,
                        "start_seconds": started - origin,
                        "host_seconds": perf_counter() - started,
                        "events": (start_event, end_event),
                    }
                )
            # Drop Python references after graph release; async sends own buffers.
            del inputs, output
            if self.transport.debug:
                logger.info("rank=%s task end %s", self.rank, task)
        self.transport.finish()
        if records:
            raise RuntimeError("Unreleased activation graphs at iteration end")
        if dist.is_initialized():
            dist.all_reduce(loss)
        if trace and self.device.type == "cuda":
            torch.cuda.synchronize()
        for entry in timeline:
            begin, end = entry.pop("events")
            entry["device_seconds"] = begin.elapsed_time(end) / 1000 if begin is not None else None
            entry["task"] = entry["task"].__dict__
        return StepResult(float(loss.item()) / denominator, peak_graphs, self.transport.peak_pending_bytes, timeline)


def verify_step(pipeline: Pipeline, batches: list[Batch], *, seed: int, atol: float, rtol: float) -> dict[str, float]:
    """Compare loss, every local gradient, and an SGD update against full autograd.

    Call after Pipeline.run. This helper applies one SGD update to the pipeline;
    use a fresh model afterwards for benchmarking. Reference construction uses
    the same seed, dimensions, precision and data; no distributed sums of shard
    parameters are necessary. A missing gradient is checked as strictly as a value.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        reference = DenseVLM(pipeline.config).to(device=pipeline.device, dtype=pipeline.dtype)
    denominator = sum(float(batch.loss_mask.sum().item()) for batch in batches)
    reference_loss = sum(reference(batch) / denominator for batch in batches)
    reference_loss.backward()
    expected = dict(reference.named_parameters())
    largest = 0.0
    for name, parameter in pipeline.canonical_parameters().items():
        target = expected[name]
        if (parameter.grad is None) != (target.grad is None):
            raise AssertionError(f"Gradient presence mismatch: {name}")
        torch.testing.assert_close(parameter, target, atol=0, rtol=0, msg=f"Initial weights: {name}")
        if target.grad is not None:
            torch.testing.assert_close(parameter.grad, target.grad, atol=atol, rtol=rtol, msg=f"Gradient: {name}")
            largest = max(largest, float((parameter.grad.float() - target.grad.float()).abs().max().item()))
            # Check the actual optimizer independently of gradient comparisons.
    local_optimizer = torch.optim.SGD(pipeline.parameters(), lr=0.01)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    local_optimizer.step()
    reference_optimizer.step()
    for name, parameter in pipeline.canonical_parameters().items():
        torch.testing.assert_close(parameter, expected[name], atol=atol, rtol=rtol, msg=f"SGD update: {name}")
    return {"reference_loss": float(reference_loss.item()), "max_gradient_absolute_error": largest}


def tune_vision_batch_size(
    pipeline: Pipeline, candidates: tuple[int, ...], *, repeats: int, efficiency: float
) -> dict[str, object]:
    """Choose the smallest image chunk reaching a fraction of peak stage throughput.

    Profiles actual local visual shards with forward and backward. Global MAX
    timing accounts for the slowest visual slice; all ranks enter collectives.
    This is an offline heuristic, not an end-to-end speedup prediction.
    """
    if not candidates or min(candidates) < 1 or repeats < 1 or not 0 < efficiency <= 1:
        raise ValueError("Invalid vision profiling settings")
    timings = {}
    for count in sorted(set(candidates)):
        seconds = 0.0
        for shard in pipeline.shards.values():
            if shard.stage.modality != "vision":
                continue
            config: ModelConfig = pipeline.config
            images = torch.randn(
                count, 3, config.image_size, config.image_size, device=pipeline.device, dtype=pipeline.dtype
            )
            batch = Batch(torch.empty(0), torch.empty(0), torch.empty(0), images, torch.empty(0))
            inputs = (
                []
                if shard.stage.first
                else [
                    torch.randn(
                        count,
                        config.patches,
                        config.vision_hidden,
                        device=pipeline.device,
                        dtype=pipeline.dtype,
                        requires_grad=True,
                    )
                ]
            )
            for iteration in range(repeats + 2):
                if pipeline.device.type == "cuda":
                    torch.cuda.synchronize()
                begin = perf_counter()
                shard(inputs, batch, (0, count)).float().square().mean().backward()
                if pipeline.device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = perf_counter() - begin
                if iteration >= 2:
                    seconds += elapsed / repeats
                shard.zero_grad(set_to_none=True)
                for value in inputs:
                    value.grad = None
        measured = torch.tensor(seconds, device=pipeline.device, dtype=torch.float64)
        if dist.is_initialized():
            dist.all_reduce(measured, op=dist.ReduceOp.MAX)
        timings[count] = float(measured.item())
    rates = {count: count / seconds for count, seconds in timings.items()}
    selected = min(count for count, rate in rates.items() if rate >= efficiency * max(rates.values()))
    return {"selected": selected, "seconds": timings, "images_per_second": rates, "efficiency": efficiency}
