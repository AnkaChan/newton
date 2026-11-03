# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The (K, H) draws of chapter 3 (``jobs.py``) are today's, with ``batches_per_epoch`` for ``scene_count``."""

import dataclasses
import unittest

from experiments.lido import jobs as legacy_jobs
from experiments.lido.config import TrainConfig
from experiments.nio import jobs


@dataclasses.dataclass
class GrowthConfig:
    growth_stages: tuple = ((1, 8), (2, 16), (4, 32), (8, 64), (16, 128), (32, 128))
    growth_stage_epochs: int = 2
    iteration_counts: tuple = (1, 2, 4, 8, 16, 32)
    budget_cap: int = 2048
    batches_per_epoch: int = 64


class TestJobs(unittest.TestCase):
    def legacy(self, cfg: GrowthConfig) -> TrainConfig:
        return dataclasses.replace(
            TrainConfig(),
            scene_mode="v5",
            scene_count=cfg.batches_per_epoch,
            growth_stages=cfg.growth_stages,
            growth_stage_epochs=cfg.growth_stage_epochs,
            iteration_counts=cfg.iteration_counts,
            budget_cap=cfg.budget_cap,
        )

    def test_growth_stage_matches_the_legacy_timetable(self):
        cfg = GrowthConfig()
        for epoch in range(1, 20):
            self.assertEqual(jobs.growth_stage(epoch, cfg), legacy_jobs.growth_stage(epoch, self.legacy(cfg)))

    def test_epoch_jobs_are_the_legacy_draws(self):
        cfg = GrowthConfig(batches_per_epoch=13)
        for epoch in (1, 2, 5, 9, 12):
            new = jobs.sample_epoch_jobs(73, epoch, cfg)
            old = legacy_jobs.sample_epoch_jobs(73, epoch, self.legacy(cfg))
            self.assertEqual(new, old)
            self.assertEqual(len(new), 13)
            _, K_max, H_max = jobs.growth_stage(epoch, cfg)
            for job in new:
                self.assertEqual(job.seed, new.index(job))
                self.assertLessEqual(job.K, K_max)
                self.assertLessEqual(job.H, H_max)
                self.assertLessEqual(job.K * job.H, cfg.budget_cap)
                self.assertEqual(job.K & (job.K - 1), 0)

    def test_assign_is_the_legacy_lpt_with_a_common_update_count(self):
        cfg = GrowthConfig(batches_per_epoch=10)
        drawn = jobs.sample_epoch_jobs(5, 7, cfg)
        for rank_count in (1, 2, 4):
            queues, U = jobs.assign(drawn, rank_count)
            old_queues, old_U = legacy_jobs.assign(drawn, rank_count, 1)
            self.assertEqual(queues, old_queues)
            self.assertEqual(U, old_U)
            self.assertEqual(len(queues), rank_count)
            self.assertEqual(sum(len(q) for q in queues), 10)
            self.assertEqual(U, max(sum(j.K * j.H for j in q) for q in queues))

    def test_assign_of_nothing_is_idle(self):
        self.assertEqual(jobs.assign([], 3), ([[], [], []], 0))


if __name__ == "__main__":
    unittest.main()
