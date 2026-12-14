# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DIP's three modality passes on Bridge's native TP/PP/DP training stack."""

from __future__ import annotations

import contextlib
import heapq
import logging
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from megatron.core.pipeline_parallel.schedules import backward_step, forward_step
from megatron.core.utils import get_model_config, unwrap_model
from schedule import Edge, Stage, Task

from megatron.bridge.models.qwen_omni.modeling_qwen3_omni.thinker_model import OmniEncoderFeatures
from megatron.bridge.models.qwen_omni.qwen3_omni_step import _normalize_multimodal_inputs, get_batch_from_iterator


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Receive:
    """Stage a tensor as soon as its producer finishes, before later TP work."""

    source: Task
    target: Task


@dataclass
class OmniPlan:
    """Compute and communication action lists with a common topological order."""

    stages: tuple[Stage, ...]
    edges: tuple[Edge, ...]
    actions: tuple[tuple[Task | Receive, ...], ...]


def make_plan(config: Any, *, count: int, pp_size: int, max_inflight: int) -> OmniPlan:
    """Create independent vision/audio passes feeding the language pass.

    Each modality has its own pipeline pass across the same physical ranks.
    """
    stages = []
    depths = (
        config.thinker_config.vision_config.depth,
        config.thinker_config.audio_config.encoder_layers,
        config.num_layers,
    )
    for modality, depth in zip(("vision", "audio", "language"), depths):
        for rank in range(pp_size):
            stages.append(
                Stage(
                    len(stages),
                    rank,
                    modality,
                    depth * rank // pp_size,
                    depth * (rank + 1) // pp_size,
                    rank == 0,
                    rank == pp_size - 1,
                )
            )
    dependencies = {}
    edges = []
    for mb in range(count):
        for stage in stages:
            task = Task(mb, 0, stage.index)
            dependencies[task] = set()
            dependencies[task.reverse()] = {task}
        for offset in (0, pp_size, 2 * pp_size):
            for rank in range(pp_size - 1):
                edges.append(Edge(Task(mb, 0, offset + rank), Task(mb, 0, offset + rank + 1), 0))
        edges.extend(
            (
                Edge(Task(mb, 0, pp_size - 1), Task(mb, 0, 2 * pp_size), 0),
                Edge(Task(mb, 0, 2 * pp_size - 1), Task(mb, 0, 2 * pp_size), 1),
            )
        )
    for edge in edges:
        dependencies[edge.target].add(edge.source)
        dependencies[edge.source.reverse()].add(edge.target.reverse())
    transfers = defaultdict(list)
    for edge in edges:
        transfers[edge.source].append(edge.target)
        transfers[edge.target.reverse()].append(edge.source.reverse())
    for stage in stages:
        for mb in range(1, count):
            earlier, later = Task(mb - 1, 0, stage.index), Task(mb, 0, stage.index)
            dependencies[later].add(earlier)
            dependencies[later.reverse()].add(earlier.reverse())
    for mb in range(max_inflight, count):
        done = {Task(mb - max_inflight, 0, 0, True), Task(mb - max_inflight, 0, pp_size, True)}
        dependencies[Task(mb, 0, 0)].update(done)
        dependencies[Task(mb, 0, pp_size)].update(done)

    children = defaultdict(list)
    remaining = {task: len(parents) for task, parents in dependencies.items()}
    ready = [set() for _ in range(pp_size)]
    for task, parents in dependencies.items():
        for parent in parents:
            children[parent].append(task)
        if not parents:
            ready[stages[task.stage].rank].add(task)
    busy, events = set(), []
    rows = [[] for _ in range(pp_size)]
    prefer_backward = [False] * pp_size
    now, completed = 0, 0
    while completed < len(dependencies):
        for rank in range(pp_size):
            if rank in busy or not ready[rank]:
                continue
            task = min(ready[rank], key=lambda t: (t.backward != prefer_backward[rank], t.microbatch, t.stage))
            ready[rank].remove(task)
            rows[rank].append(task)
            busy.add(rank)
            prefer_backward[rank] = not task.backward
            heapq.heappush(events, (now + (2 if task.backward else 1), task))
        if not events:
            raise RuntimeError("DIP Omni DAG has a dependency cycle")
        now = events[0][0]
        while events and events[0][0] == now:
            _, task = heapq.heappop(events)
            busy.remove(stages[task.stage].rank)
            completed += 1
            # Stage receives at producer completion, even if the consuming
            # compute comes later. Leaving an unmatched NCCL send outstanding
            # while launching subsequent TP collectives can deadlock under
            # CUDA_DEVICE_MAX_CONNECTIONS=1. Explicit communication actions
            # preserve the DAG's global order and bound staging by admission.
            for target in transfers[task]:
                if stages[target.stage].rank != stages[task.stage].rank:
                    rows[stages[target.stage].rank].append(Receive(task, target))
            for child in sorted(children[task]):
                remaining[child] -= 1
                if not remaining[child]:
                    ready[stages[child.stage].rank].add(child)
    return OmniPlan(tuple(stages), tuple(edges), tuple(tuple(row) for row in rows))


class Channels:
    """Preinitialized FIFO channels per logical edge, replicated across TP and DP."""

    def __init__(self, plan: OmniPlan, pp_group: dist.ProcessGroup) -> None:
        self.rank = dist.get_rank()
        self.ranks = tuple(dist.get_process_group_ranks(pp_group))
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, self.ranks)
        layouts = sorted(set(gathered))
        links = sorted({(edge.source.stage, edge.target.stage) for edge in plan.edges})
        self.groups, self.pending, self.mailbox = {}, [], {}
        for ranks in layouts:
            for source, target in links:
                for a, b in ((source, target), (target, source)):
                    src, dst = ranks[plan.stages[a].rank], ranks[plan.stages[b].rank]
                    if src == dst:
                        continue
                    group = dist.new_group(sorted((src, dst)))
                    if self.rank in (src, dst):
                        value = torch.zeros(1, device="cuda")
                        if self.rank == src:
                            dist.isend(value, dst=dst, group=group).wait()
                        else:
                            dist.irecv(value, src=src, group=group).wait()
                    if ranks == self.ranks:
                        self.groups[a, b] = group
        self.stages = plan.stages

    def send(self, source: Task, *, target: Task, tensor: torch.Tensor) -> None:
        """Keep send storage alive until NCCL has completed the operation."""
        self.pending = [(work, value) for work, value in self.pending if not work.is_completed()]
        tensor = tensor.detach().contiguous()
        destination = self.ranks[self.stages[target.stage].rank]
        if destination == self.rank:
            self.mailbox[source, target] = tensor
        else:
            self.pending.append(
                (dist.isend(tensor, dst=destination, group=self.groups[source.stage, target.stage]), tensor)
            )

    def receive(self, source: Task, *, target: Task, shape: tuple[int, ...]) -> torch.Tensor:
        """Wait for the exact producer needed by the current task."""
        sender = self.ranks[self.stages[source.stage].rank]
        if sender == self.rank:
            return self.mailbox.pop((source, target))
        tensor = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        dist.irecv(tensor, src=sender, group=self.groups[source.stage, target.stage]).wait()
        return tensor

    def finish(self) -> None:
        """Drain communication at the optimizer boundary."""
        for work, _ in self.pending:
            work.wait()
        self.pending.clear()
        if self.mailbox:
            raise RuntimeError("Unconsumed DIP messages")


class OmniSchedule:
    """Bridge-compatible forward/backward schedule; native DDP and Adam stay intact."""

    def __init__(self, *, max_inflight: int) -> None:
        self.max_inflight = max_inflight
        self.channels = None

    def __call__(
        self,
        *,
        forward_step_func: Any,
        data_iterator: Any,
        model: list[Any],
        num_microbatches: int,
        seq_length: int,
        micro_batch_size: int,
        pg_collection: Any,
        forward_only: bool = False,
        **kwargs: Any,
    ) -> list[dict[str, torch.Tensor]]:
        if forward_only or micro_batch_size != 1 or len(model) != 1:
            raise ValueError("DIP Omni benchmark requires training, MBS=1, and one composite model chunk")
        raw = unwrap_model(model[0])
        config = get_model_config(model[0])
        pp_size, pp_rank = pg_collection.pp.size(), pg_collection.pp.rank()
        plan = make_plan(config, count=num_microbatches, pp_size=pp_size, max_inflight=self.max_inflight)
        if self.channels is None:
            self.channels = Channels(plan, pg_collection.pp)
        batches, media, audio = [], [], []
        for _ in range(num_microbatches):
            batch = get_batch_from_iterator(data_iterator, is_first_pp_stage=True, is_last_pp_stage=True)
            batches.append(batch)
            normalized = _normalize_multimodal_inputs(batch)
            if not len(normalized["image_grid_thw"]) or not len(normalized["audio_feature_lengths"]):
                raise ValueError("The DIP benchmark requires both images and audio clips in every sample")
            media.append(normalized)
            audio.append(raw.dip_audio.prepare(normalized))
        incoming, outgoing = defaultdict(list), defaultdict(list)
        for edge in plan.edges:
            incoming[edge.target].append(edge)
            outgoing[edge.source].append(edge)
        for edges in incoming.values():
            edges.sort(key=lambda edge: edge.slot)

        def shape(task: Task) -> tuple[int, ...]:
            stage = plan.stages[task.stage]
            if stage.modality == "vision":
                vision = config.thinker_config.vision_config
                patches = int(media[task.microbatch]["image_grid_thw"].prod(-1).sum().item())
                merged = patches // vision.spatial_merge_size**2
                stacks = sum(index < stage.stop for index in vision.deepstack_visual_indexes)
                length = (
                    (stacks + 1) * merged * vision.out_hidden_size
                    if stage.last
                    else patches * vision.hidden_size + stacks * merged * vision.out_hidden_size
                )
                return (length,)
            if stage.modality == "audio":
                width = config.hidden_size if stage.last else config.thinker_config.audio_config.d_model
                return (audio[task.microbatch]["tokens"] * width,)
            return (
                seq_length // (pg_collection.tp.size() if config.sequence_parallel else 1),
                micro_batch_size,
                config.hidden_size,
            )

        records, metrics, received = {}, [], {}
        debug = os.environ.get("DIP_DEBUG") == "1"

        def take(source: Task, target: Task) -> torch.Tensor:
            if plan.stages[source.stage].rank == pp_rank:
                return self.channels.receive(source, target=target, shape=shape(source))
            return received.pop((source, target))

        with config.no_sync_func() if config.no_sync_func else contextlib.nullcontext():
            for action in plan.actions[pp_rank]:
                if isinstance(action, Receive):
                    payload_shape = shape(action.target.reverse()) if action.source.backward else shape(action.source)
                    received[action.source, action.target] = self.channels.receive(
                        action.source,
                        target=action.target,
                        shape=payload_shape,
                    )
                    continue
                task = action
                if debug:
                    logger.info("DIP rank=%d task=%s", dist.get_rank(), task)
                stage = plan.stages[task.stage]
                if not task.backward:
                    if debug:
                        logger.info("DIP rank=%d receiving inputs %s", dist.get_rank(), task)
                    inputs = [take(edge.source, task).detach().requires_grad_(True) for edge in incoming[task]]
                    if debug:
                        logger.info("DIP rank=%d computing forward %s", dist.get_rank(), task)
                    if stage.modality == "vision":
                        output = raw.dip_vision(inputs, media[task.microbatch])
                    elif stage.modality == "audio":
                        output = raw.dip_audio(inputs, audio[task.microbatch])
                    else:
                        if stage.first:
                            vision = config.thinker_config.vision_config
                            count = len(vision.deepstack_visual_indexes) + 1
                            features = inputs[0].view(count, -1, config.hidden_size)
                            raw.thinker.external_features.append(
                                OmniEncoderFeatures(
                                    features[0], list(features[1:].unbind(0)), inputs[1].view(-1, config.hidden_size)
                                )
                            )
                        output, _ = forward_step(
                            forward_step_func,
                            iter([batches[task.microbatch]]),
                            model[0],
                            num_microbatches,
                            None if stage.first else inputs[0],
                            metrics,
                            config,
                            cp_group_size=1,
                            is_first_microbatch=task.microbatch == 0,
                            current_microbatch=task.microbatch,
                            is_last_stage=stage.last,
                        )
                    records[task] = inputs, output
                    if outgoing[task] and tuple(output.shape) != shape(task):
                        raise RuntimeError(
                            f"DIP payload mismatch: {task} actual={tuple(output.shape)} expected={shape(task)}"
                        )
                    if debug:
                        logger.info("DIP rank=%d forward done %s shape=%s", dist.get_rank(), task, tuple(output.shape))
                    for edge in outgoing[task]:
                        self.channels.send(task, target=edge.target, tensor=output)
                else:
                    forward = task.reverse()
                    inputs, output = records.pop(forward)
                    successors = outgoing[forward]
                    gradient = take(successors[0].target.reverse(), task) if successors else None
                    gradients = backward_step(inputs, output, gradient, config)
                    for edge in incoming[forward]:
                        if gradients[edge.slot] is None:
                            raise RuntimeError(f"Missing DIP gradient at {forward}, slot={edge.slot}")
                        self.channels.send(task, target=edge.source.reverse(), tensor=gradients[edge.slot])
                del inputs, output
        self.channels.finish()
        if records or received or raw.thinker.external_features:
            raise RuntimeError("Unconsumed DIP graphs or feature queue")
        config.finalize_model_grads_func(model, None)
        return metrics
