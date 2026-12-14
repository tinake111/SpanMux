# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Focused GPU tests; executed directly so no extra test dependency is required."""

from __future__ import annotations

import unittest
from dataclasses import replace

import torch
from model import DenseVLM, ModelConfig, make_batches
from runtime import Pipeline, verify_step
from schedule import Task, build_plan, make_stages


class ScheduleTests(unittest.TestCase):
    def test_fifo_dependencies_and_admission(self) -> None:
        for pp in (1, 2, 3, 4):
            stages = make_stages(pp_size=pp, vision_layers=8, language_layers=8, separated=True, vision_ranks=1)
            for limit in (1, 2, 4):
                plan = build_plan(stages, (0, 5, 1, 0, 7), vision_batch_size=2, max_inflight=limit)
                self.assertEqual(plan.parts[1], ((0, 2), (2, 4), (4, 5)))
                self.assertEqual(plan.parts[0], ())
                self.assertEqual(
                    plan.actions, build_plan(stages, (0, 5, 1, 0, 7), vision_batch_size=2, max_inflight=limit).actions
                )
                pending = dict.fromkeys(plan.dependencies, 0)
                positions = [0] * pp
                complete = set()
                while len(complete) != len(pending):
                    made_progress = False
                    for rank, row in enumerate(plan.actions):
                        if positions[rank] < len(row):
                            task = row[positions[rank]]
                            if plan.dependencies[task] <= complete:
                                complete.add(task)
                                positions[rank] += 1
                                made_progress = True
                    self.assertTrue(made_progress, "Per-rank lists must not introduce a deadlock")
                for stage in stages:
                    for backward in (False, True):
                        row = [
                            task
                            for task in plan.actions[stage.rank]
                            if task.stage == stage.index and task.backward == backward
                        ]
                        self.assertEqual(row, sorted(row))

    def test_standard_1f1b_zero_images(self) -> None:
        stages = make_stages(pp_size=2, vision_layers=4, language_layers=4, separated=False, vision_ranks=1)
        plan = build_plan(stages, (0, 5, 1, 0), vision_batch_size=None, max_inflight=1, standard_1f1b=True)
        self.assertEqual(plan.parts[0], ((0, 0),))
        self.assertEqual(plan.actions[0][:3], (Task(0, 0, 0), Task(1, 0, 0), Task(0, 0, 0, True)))
        self.assertEqual(plan.actions[1][:2], (Task(0, 0, 1), Task(0, 0, 1, True)))

    def test_invalid_inputs(self) -> None:
        stages = make_stages(pp_size=1, vision_layers=2, language_layers=2, separated=True, vision_ranks=1)
        for counts, size, limit in (((), 2, 1), ((-1,), 2, 1), ((1,), 0, 1), ((1,), 2, 0)):
            with self.assertRaises(ValueError):
                build_plan(stages, counts, vision_batch_size=size, max_inflight=limit)


class NumericalGPUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("These tests must be submitted to a GPU node")
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def setUp(self) -> None:
        self.config = ModelConfig(2, 2, 32, 48, 4, 16, 8, 12, 32)
        self.device = torch.device("cuda", 0)

    def _verify(self, counts: tuple[int, ...], chunk: int | None, *, zero_first_mask: bool = False) -> None:
        torch.manual_seed(1234)
        full = DenseVLM(self.config)
        stages = make_stages(pp_size=1, vision_layers=2, language_layers=2, separated=True, vision_ranks=1)
        pipeline = Pipeline(full, stages, device=self.device, dtype=torch.float32)
        batches = [
            batch.to(self.device, torch.float32)
            for batch in make_batches(self.config, counts, micro_batch_size=2, seed=77)
        ]
        if zero_first_mask:
            batches[0].loss_mask.zero_()
        plan = build_plan(stages, counts, vision_batch_size=chunk, max_inflight=2)
        result = pipeline.run(plan, batches, trace=True)
        expected = verify_step(pipeline, batches, seed=1234, atol=2e-5, rtol=2e-4)
        self.assertAlmostEqual(result.loss, expected["reference_loss"], places=5)
        self.assertEqual(len(result.trace), len(plan.actions[0]))
        self.assertFalse(pipeline.transport.mailbox)
        pipeline.transport.close()

    def test_tail_zero_images_and_multiple_samples(self) -> None:
        self._verify((0, 5, 1, 7), 2)

    def test_unsplit(self) -> None:
        self._verify((5, 2), None)

    def test_all_text(self) -> None:
        self._verify((0, 0), 2)

    def test_masked_microbatch(self) -> None:
        self._verify((5, 3), 2, zero_first_mask=True)

    def test_reject_duplicate_image_slots(self) -> None:
        batch = make_batches(self.config, (2,), micro_batch_size=2, seed=4)[0]
        bad = replace(batch, image_positions=batch.image_positions[:1].expand(2, 2))
        with self.assertRaisesRegex(ValueError, "unique"):
            bad.validate(self.config)

    def test_reject_all_masked_global_batch(self) -> None:
        torch.manual_seed(1234)
        full = DenseVLM(self.config)
        stages = make_stages(pp_size=1, vision_layers=2, language_layers=2, separated=True, vision_ranks=1)
        pipeline = Pipeline(full, stages, device=self.device, dtype=torch.float32)
        batch = make_batches(self.config, (0,), micro_batch_size=2, seed=4)[0].to(self.device, torch.float32)
        batch.loss_mask.zero_()
        plan = build_plan(stages, (0,), vision_batch_size=2, max_inflight=1)
        with self.assertRaisesRegex(ValueError, "useful"):
            pipeline.run(plan, [batch])
        pipeline.transport.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
