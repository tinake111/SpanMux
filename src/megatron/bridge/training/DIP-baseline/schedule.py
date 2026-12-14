# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic dependency scheduling for modality-separated pipeline training.

This module deliberately has no torch dependency. Timings are only scheduling
hints; the executor waits for actual tensors, never for simulated timestamps.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    """A contiguous slice of one modality, statically placed on a PP rank."""

    index: int
    rank: int
    modality: str
    start: int
    stop: int
    first: bool
    last: bool


@dataclass(frozen=True, order=True)
class Task:
    """One forward or backward invocation of a stage."""

    microbatch: int
    part: int
    stage: int
    backward: bool = False

    def reverse(self) -> Task:
        """Return the matching invocation in the other direction."""
        return Task(self.microbatch, self.part, self.stage, not self.backward)


@dataclass(frozen=True)
class Edge:
    """Forward tensor dependency; backward uses the reverse edge and input slot."""

    source: Task
    target: Task
    slot: int


@dataclass
class Plan:
    """Complete DAG and independent action lists for all physical ranks."""

    stages: tuple[Stage, ...]
    parts: tuple[tuple[tuple[int, int], ...], ...]
    edges: tuple[Edge, ...]
    dependencies: dict[Task, set[Task]]
    actions: tuple[tuple[Task, ...], ...]
    estimated_seconds: float


def make_stages(
    *, pp_size: int, vision_layers: int, language_layers: int, separated: bool, vision_ranks: int
) -> tuple[Stage, ...]:
    """Partition layers, either across all ranks per modality or in one pass."""
    if pp_size < 1 or (not separated and (pp_size < 2 or not 0 < vision_ranks < pp_size)):
        raise ValueError("Mixed pipeline requires PP >= 2 and 0 < vision_ranks < PP")
    placement = (
        (("vision", range(pp_size), vision_layers), ("language", range(pp_size), language_layers))
        if separated
        else (
            ("vision", range(vision_ranks), vision_layers),
            ("language", range(vision_ranks, pp_size), language_layers),
        )
    )
    stages: list[Stage] = []
    for modality, ranks, layers in placement:
        if layers < len(ranks):
            raise ValueError(f"{modality} needs at least {len(ranks)} layers")
        for local, rank in enumerate(ranks):
            stages.append(
                Stage(
                    len(stages),
                    rank,
                    modality,
                    layers * local // len(ranks),
                    layers * (local + 1) // len(ranks),
                    local == 0,
                    local == len(ranks) - 1,
                )
            )
    return tuple(stages)


def build_plan(
    stages: tuple[Stage, ...],
    image_counts: tuple[int, ...],
    *,
    vision_batch_size: int | None,
    max_inflight: int,
    stage_seconds: dict[int, float] | None = None,
    standard_1f1b: bool = False,
) -> Plan:
    """Build FIFO tensor channels and a dependency-safe 1F1B greedy schedule.

    Args:
        stages: Fixed model placement, vision followed by language.
        image_counts: Number of flattened images in each LM microbatch.
        vision_batch_size: Image chunk size; None means no splitting.
        max_inflight: Admission limit on whole LM microbatches, including their
            visual graphs. Limits graph storage without per-rank admission deadlocks.
        stage_seconds: Optional per-stage forward timing at one vision chunk or
            one LM microbatch. Backward is estimated at twice forward.
        standard_1f1b: Enforce the conventional warmup/1F1B/cooldown rank order.
            Only valid for the mixed, unsplit one-stage-per-rank placement.
    """
    if not image_counts or any(n < 0 for n in image_counts):
        raise ValueError("Image counts must be a nonempty sequence of nonnegative integers")
    if max_inflight < 1 or (vision_batch_size is not None and vision_batch_size < 1):
        raise ValueError("Admission limit and vision batch size must be positive")
    pp_size = max(stage.rank for stage in stages) + 1
    vision = [stage for stage in stages if stage.modality == "vision"]
    language = [stage for stage in stages if stage.modality == "language"]
    if not vision or not language:
        raise ValueError("Both modalities are required")
    parts = tuple(
        tuple((start, min(start + (vision_batch_size or n), n)) for start in range(0, n, vision_batch_size or n or 1))
        for n in image_counts
    )
    if standard_1f1b:
        # Stock schedules invoke every stage for every LM microbatch, including
        # zero-sized vision payloads. Keep this behavior for the matched baseline.
        parts = tuple(chunks or ((0, 0),) for chunks in parts)
    deps: dict[Task, set[Task]] = {}
    edges: list[Edge] = []
    for mb, chunks in enumerate(parts):
        for stage in stages:
            for part in range(len(chunks) if stage.modality == "vision" else 1):
                forward = Task(mb, part, stage.index)
                deps[forward] = set()
                deps[forward.reverse()] = {forward}
        for part in range(len(chunks)):
            chain = [Task(mb, part, stage.index) for stage in vision]
            edges.extend(Edge(a, b, 0) for a, b in zip(chain, chain[1:]))
            edges.append(Edge(chain[-1], Task(mb, 0, language[0].index), part))
        chain = [Task(mb, 0, stage.index) for stage in language]
        edges.extend(Edge(a, b, 0) for a, b in zip(chain, chain[1:]))
    for edge in edges:
        deps[edge.target].add(edge.source)
        deps[edge.source.reverse()].add(edge.target.reverse())

    # FIFO in each stage and direction is also the matching contract for NCCL,
    # which ignores message tags. Each logical edge/direction has its own group.
    for stage in stages:
        forwards = sorted(task for task in deps if task.stage == stage.index and not task.backward)
        for earlier, later in zip(forwards, forwards[1:]):
            deps[later].add(earlier)
            deps[later.reverse()].add(earlier.reverse())

    if standard_1f1b:
        if len(stages) != pp_size or vision_batch_size is not None:
            raise ValueError("Standard 1F1B requires a mixed unsplit pipeline")
        for stage in stages:
            forwards = sorted(task for task in deps if task.stage == stage.index and not task.backward)
            warmup = min(pp_size - stage.rank - 1, len(forwards))
            order = list(forwards[:warmup])
            for i in range(len(forwards) - warmup):
                order.extend((forwards[warmup + i], forwards[i].reverse()))
            order.extend(task.reverse() for task in forwards[len(forwards) - warmup :])
            for earlier, later in zip(order, order[1:]):
                deps[later].add(earlier)
        # The stock schedule controls admission itself; a smaller user window
        # could contradict its fixed warmup and create a dependency cycle.
    else:
        for mb in range(max_inflight, len(parts)):
            previous = mb - max_inflight
            done = (
                Task(previous, len(parts[previous]) - 1, vision[0].index, True)
                if parts[previous]
                else Task(previous, 0, language[0].index, True)
            )
            for task in deps:
                if task.microbatch == mb and not task.backward:
                    deps[task].add(done)

    children: dict[Task, list[Task]] = defaultdict(list)
    remaining = {task: len(parents) for task, parents in deps.items()}
    ready: list[set[Task]] = [set() for _ in range(pp_size)]
    for task, parents in deps.items():
        for parent in parents:
            children[parent].append(task)
        if not parents:
            ready[stages[task.stage].rank].add(task)
    actions: list[list[Task]] = [[] for _ in range(pp_size)]
    prefer_backward = [False] * pp_size
    busy = set()
    events: list[tuple[float, Task]] = []
    now = 0.0
    completed = 0
    while completed < len(deps):
        for rank in range(pp_size):
            if rank in busy or not ready[rank]:
                continue
            candidates = ready[rank]
            task = min(
                candidates,
                key=lambda t: (t.backward != prefer_backward[rank], t.microbatch, t.part, t.stage),
            )
            candidates.remove(task)
            actions[rank].append(task)
            busy.add(rank)
            prefer_backward[rank] = not task.backward
            seconds = (stage_seconds or {}).get(task.stage, 1.0)
            if seconds <= 0:
                raise ValueError("Stage timing must be positive")
            heapq.heappush(events, (now + seconds * (2 if task.backward else 1), task))
        if not events:
            raise ValueError("Schedule deadlock: admission/FIFO constraints cannot be satisfied")
        now = events[0][0]
        while events and events[0][0] == now:
            _, task = heapq.heappop(events)
            busy.remove(stages[task.stage].rank)
            completed += 1
            for child in sorted(children[task]):
                remaining[child] -= 1
                if not remaining[child]:
                    ready[stages[child.stage].rank].add(child)
    return Plan(stages, parts, tuple(edges), deps, tuple(tuple(row) for row in actions), now)
