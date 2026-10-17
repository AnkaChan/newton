# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Active replay must follow the prescribed physical scene motion."""

import unittest

import torch

from experiments.lido import hex as hx
from experiments.lido.equilibrium_data import EquilibriumSpec, build_query, generate_equilibrium
from experiments.lido.equilibrium_finetune import ActiveReplay
from experiments.lido.step import Step
from experiments.lido.structs import QueryOutput


class TestActiveReplayPrescribedPins(unittest.TestCase):
    def test_eighth_query_advances_prescribed_pins(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        teacher = Step(None)
        record = generate_equilibrium(EquilibriumSpec(seed=616, kind="pinned", cell_counts=(1, 1, 1)))
        batch, _, _ = build_query(record, teacher, dtype=torch.float64)
        self.addCleanup(batch.release)
        batch.set_pinning(
            0,
            {"kind": "translate", "direction": [1.0, 0.0, 0.0], "amplitude": 1.0, "duration": 10},
            offset=[-0.5, 1.0, -0.5],
        )
        expected_positions, expected_velocity = batch.prescribed(1)
        self.assertFalse(torch.equal(batch.X[batch.pinned], expected_positions[batch.pinned]))
        output = QueryOutput(
            E_before=batch.E.clone(),
            E_after=batch.E.clone(),
            gX_after=batch.gX.clone(),
            cand_after=batch.x.clone(),
            dm_world=hx.modes(torch.zeros_like(batch.x)[batch.cells], batch.hc),
            g_world=teacher.fusion.project_gradient(batch, batch.gX),
            residual=torch.zeros(batch.O, dtype=batch.x.dtype),
            inverted=torch.zeros(batch.O, dtype=batch.x.dtype),
        )
        replay = ActiveReplay.__new__(ActiveReplay)
        replay.teacher, replay.batch, replay.queries = teacher, batch, 7
        replay.commit(output)
        torch.testing.assert_close(batch.X[batch.pinned], expected_positions[batch.pinned], rtol=0.0, atol=0.0)
        torch.testing.assert_close(batch.V[batch.pinned], expected_velocity[batch.pinned], rtol=0.0, atol=0.0)
        self.assertEqual(int(batch.manip_step[0]), 1)


if __name__ == "__main__":
    unittest.main()
