# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The (K, H) draws of the Trainer (design chapter 3, 3.4 and 3.5): today's ``jobs.py`` with ``batches_per_epoch``
in place of ``scene_count`` (``jobs.py:22-26, 34-60, 62-74`` of ``experiments/lido``).

A ``Job`` is the frozen ``(seed, K, H)`` of one batch: H ~ U{1..H_max} and K uniform over the powers of two at most
K_max with K H at most the budget cap, K_max and H_max from the growth table of the epoch. The jobs of an epoch are
assigned to the ranks by LPT on K H, and every rank runs the common update count U = max_rank sum K H of its queue
(an idle rank contributes zero gradients, chapter 3, 3.6).
"""

from __future__ import annotations

import math

import numpy as np

from ._legacy import Job

__all__ = ["Job", "assign", "growth_stage", "sample_epoch_jobs"]


def growth_stage(epoch: int, config) -> tuple[int, int, int]:
    """(stage index, K_max, H_max) of a 1-based epoch; the timetable advances every ``growth_stage_epochs`` and
    stays on its last row (``jobs.py:22-26``)."""
    stage = min((int(epoch) - 1) // int(config.growth_stage_epochs), len(config.growth_stages) - 1)
    K_max, H_max = config.growth_stages[stage]
    return stage, int(K_max), int(H_max)


def sample_epoch_jobs(master_seed: int, epoch: int, config) -> list[Job]:
    """One ``Job`` per batch of the epoch, seed = batch index, with today's draws and seed stream
    (``jobs.py:34-60``): H ~ U{1..H_max}, K uniform over the admissible powers of two."""
    _, K_max, H_max = growth_stage(epoch, config)
    rng = np.random.default_rng(np.random.SeedSequence([int(master_seed), int(epoch), 7331]))
    jobs = []
    for index in range(int(config.batches_per_epoch)):
        H = int(rng.integers(1, H_max + 1))
        ks = [int(k) for k in config.iteration_counts if k & (k - 1) == 0 and k <= K_max and k * H <= config.budget_cap]
        jobs.append(Job(seed=index, K=int(rng.choice(ks)), H=H))
    return jobs


def assign(jobs: list[Job], rank_count: int) -> tuple[list[list[Job]], int]:
    """LPT by K H: the longest job first onto the least loaded rank; U = the largest rank load, at least the longest
    job (``jobs.py:62-74`` with one batch per rank at a time)."""
    queues: list[list[Job]] = [[] for _ in range(int(rank_count))]
    load = [0] * int(rank_count)
    for job in sorted(jobs, key=lambda j: -j.K * j.H):
        r = load.index(min(load))
        queues[r].append(job)
        load[r] += job.K * job.H
    if not jobs:
        return queues, 0
    longest = max(j.K * j.H for j in jobs)
    return queues, max(math.ceil(max(load)), longest)
