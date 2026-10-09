# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""`bench.states`: records, `restore_state`, the two-driver harvest, the manifest, replacements, the drift guard.

Everything runs on the CPU on 1000-cell bench scenes with fresh tiny networks as the drivers (their zero-initialised
heads leave the candidate at `Y`, so the rollouts are cheap and finite). The reference solver is mocked where a
test needs a reference: the solver module is implemented elsewhere."""

import dataclasses
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from experiments.lido import physics
from experiments.lido.augment import Augmenter
from experiments.lido.bench import reference, scene_sets, states
from experiments.lido.bench import schema as S
from experiments.lido.bench.cli import checkpoint_label
from experiments.lido.config import TrainConfig
from experiments.lido.fusion import Fusion
from experiments.lido.grid import GridCache
from experiments.lido.network import Net
from experiments.lido.step import Step, translation_options

SCRATCH = Path(
    "/run/openclaw/horde/claude-1000/-home-horde/6f2dbbfa-ee69-4521-a503-7727aff141b1/scratchpad/bench_tmp/states"
)
CELLS = 1000
STEPS = (0, 2)
QUERIES = 2


def setUpModule():
    """Four torch threads: the 128-core VM oversubscribes the small CPU kernels with the default thread count
    (measured 288 s against about 60 s for this module)."""
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def small_cfg(**kw) -> TrainConfig:
    """A fast CPU base config: box bodies, the v5 world without the well, a tiny network."""
    d = {
        "scene_mode": "v5",
        "scene_curriculum": False,
        "world_well": False,
        "body_shapes": "box",
        "scene_cells": CELLS,
        "device": "cpu",
        "pinned_body_fraction": 1 / 3,
        "resting_body_fraction": 0.3,
        "beam_fraction": 0.1,
        "hidden_dim": 24,
        "edge_hidden_dim": 12,
        "num_heads": 2,
        "contact_hidden_dim": 8,
    }
    d.update(kw)
    return TrainConfig.from_dict(d)


def temp_dir() -> Path:
    base = SCRATCH if SCRATCH.parent.parent.is_dir() else None
    if base is not None:
        base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="states_", dir=base))


def save_driver(path: Path, cfg: TrainConfig, *, seed: int, epoch: int, step_cap: float) -> None:
    """A checkpoint of a fresh network in the trainer's format with its own step cap."""
    torch.manual_seed(seed)
    net = Net.from_config(cfg)
    torch.save(
        {
            "network_state": net.state_dict(),
            "epoch": epoch,
            "updates_done": 0,
            "config": cfg.to_dict(),
            "step_cap_state": {"advanced": 3, "last_metric": None},
            "step_cap": step_cap,
        },
        path,
    )


def fresh_step(cfg: TrainConfig, seed: int = 0) -> Step:
    torch.manual_seed(seed)
    return Step(Net.from_config(cfg), Fusion(batched=True), None, noise_prob=0.0, **translation_options(cfg))


def harvest_one(cfg: TrainConfig, scene_index: int, steps=STEPS, spare_steps: int = 0):
    """`harvest_scene` on the CPU under `physics.DETERMINISTIC`, as the harvest workers and tier A run it."""
    grids, aug = GridCache("cpu"), Augmenter("cpu")
    step = fresh_step(cfg)
    old = physics.DETERMINISTIC
    physics.DETERMINISTIC = True
    try:
        return states.harvest_scene(
            step,
            cfg,
            scene_index,
            grids=grids,
            aug=aug,
            device="cpu",
            steps=steps,
            queries_per_step=QUERIES,
            cells=CELLS,
            spare_steps=spare_steps,
            driver="test/driver",
        )
    finally:
        physics.DETERMINISTIC = old


def fake_solution(batch, settings=None, *, two_start=False, two_start_seed=0, device=None, shift: float = 0.01):
    """A `ReferenceSolution` without a solver: `x* = Y + shift` on the free rows, `Phi* = Phi(Y)` minus 200 loss
    floors of the scene (above the skip rule's 100)."""
    Y = batch.Y.to(torch.float64)
    x_star = Y.clone()
    free = ~batch.pinned
    x_star[free] += shift
    rms = float(((x_star - Y)[free] ** 2).sum(-1).mean().sqrt()) if int(free.sum()) else 0.0
    Phi_Y = float(batch.E.to(torch.float64).sum())
    Phi_star = Phi_Y - 200.0 * float(batch.material.floor.to(torch.float64).sum())
    cert = S.ReferenceCertificate(
        status="converged",
        residual_projected=1e-9,
        residual_raw=2e-9,
        residual_start=0.5,
        active_set_size=0,
        wall_active_count=0,
        load_rounds=1,
        Phi_star=Phi_star,
        inverted_Y=0,
        inverted_star=0,
        two_start=S.TwoStartCheck(checked=bool(two_start), agree=True if two_start else None),
        preconditioner="jacobi",
        seconds=0.0,
    )
    Q = int(batch.pairs.count)
    return reference.ReferenceSolution(
        x_star=x_star,
        load=torch.zeros(Q, dtype=torch.float64),
        Phi_star=Phi_star,
        Phi_Y=Phi_Y,
        residual_start=0.5,
        rho_floor=1e-6,
        r_floor=1e-11,
        rms_Y_star=rms,
        wall_active=torch.zeros(Q, dtype=torch.bool),
        certificate=cert,
    )


def fake_recheck(twin, x_star, load, settings):
    """The drift guard's re-check consistent with `fake_solution`, from the restored batch's energy."""
    return float(twin.E.to(torch.float64).sum()) - 200.0 * float(twin.material.floor.to(torch.float64).sum()), 1e-9


class TestRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = small_cfg()
        cls.captures, cls.truncated = harvest_one(cls.cfg, 2, steps=(0, 2), spare_steps=1)
        cls.tmp = temp_dir()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_capture_metadata(self):
        """Capture the step starts at the harvest steps and their spares with the scene's metadata filled in."""
        self.assertIsNone(self.truncated)
        self.assertEqual([s for s, _ in self.captures], [0, 1, 2, 3])
        for s, record in self.captures:
            meta = record.meta
            self.assertEqual((meta.scene_index, meta.step, meta.driver), (2, s, "test/driver"))
            self.assertEqual((meta.size_class, meta.regime), ("8k", "pinned"))
            self.assertEqual(meta.bodies, len(record.scene["bodies"]))
            self.assertEqual(len(meta.body_class), meta.bodies)
            self.assertEqual(meta.pair_count, int(record.pairs["sample"].shape[0]))
            self.assertAlmostEqual(meta.Phi_Y, float(record.E.double().sum()), places=12)
            self.assertEqual(record.config["scene_cells"], CELLS)
            self.assertEqual(record.config["pinned_body_fraction"], 0.8)
            self.assertEqual(record.manipulation_step, s)  # the pinned regime manipulates: the clock counts the steps
            self.assertEqual(record.extra["manip_step"].tolist(), [s] * meta.bodies)
        # the driver's history is empty at step 0 and filled from step 1 on
        self.assertFalse(bool(self.captures[0][1].hist_valid.any()))
        self.assertTrue(bool(self.captures[1][1].hist_valid.all()))

    def test_round_trip_bitwise(self):
        """Save and load a record: every tensor is bitwise equal, the metadata and dicts match, the hash is the
        file's."""
        _, record = self.captures[1]
        path = self.tmp / "roundtrip.pt"
        digest = states.save_record(record, path)
        self.assertEqual(digest, record.meta.sha256)
        self.assertEqual(digest, states.record_sha256(path))
        again = states.load_record(path)
        for name in ("X", "V", "X_prev", "Y", "hist_grad", "hist_update", "hist_valid", "E", "gX"):
            a, b = getattr(record, name), getattr(again, name)
            self.assertEqual(a.dtype, b.dtype, name)
            self.assertTrue(torch.equal(a, b), name)
        for name in states.PAIR_FIELDS:
            self.assertTrue(torch.equal(record.pairs[name], again.pairs[name]), name)
        for name, value in record.material.items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(value, again.material[name]), name)
            else:
                self.assertEqual(value, again.material[name])
        self.assertEqual(again.scene, record.scene)
        self.assertEqual(again.config, record.config)
        self.assertEqual(again.manipulation_step, record.manipulation_step)
        self.assertTrue(torch.equal(again.extra["manip_step"], record.extra["manip_step"]))
        for name in states.SCENE_FIELDS:  # the static partners travel with the record
            self.assertTrue(torch.equal(again.extra["contact_scene"][name], record.extra["contact_scene"][name]), name)
        self.assertIsNone(again.x_star)
        self.assertIsNone(again.meta.sha256)  # the file cannot carry its own digest; the manifest does
        self.assertEqual(dataclasses.replace(again.meta, sha256=digest).to_dict(), record.meta.to_dict())  # NaN-safe
        # a reference round-trips in float64
        record.x_star = record.Y.double() + 0.5
        record.load = torch.arange(record.pairs["sample"].shape[0], dtype=torch.float64)
        record.wall_active = record.load > 2
        states.save_record(record, path)
        again = states.load_record(path)
        self.assertEqual(again.x_star.dtype, torch.float64)
        self.assertTrue(torch.equal(again.x_star, record.x_star))
        self.assertTrue(torch.equal(again.load, record.load))
        self.assertTrue(torch.equal(again.wall_active, record.wall_active))

    def test_restore_state_reproduces_energy(self):
        """Restore a record on a fresh batch: `Y`, `E` and `gX` equal the stored values bitwise, the pairs match,
        the history is the driver's and the Picard constant is set; a stored pair list with a row removed is a
        mismatch."""
        _, record = self.captures[2]  # step 2: history valid, manipulation clock at 2
        grids, aug = GridCache("cpu"), Augmenter("cpu")
        step = fresh_step(self.cfg, seed=7)  # another network: the restore never calls it
        batch = states.batch_from_record(record, grids, aug, "cpu")
        self.assertEqual(batch.manip_step.tolist(), [2] * batch.O)
        old = physics.DETERMINISTIC
        physics.DETERMINISTIC = True
        try:
            mismatch = states.restore_state(step, batch, record)
        finally:
            physics.DETERMINISTIC = old
        self.assertFalse(mismatch)
        for name in states.SCENE_FIELDS:  # the stored contact scene is installed, not rebuilt
            self.assertTrue(torch.equal(getattr(batch.scene, name), record.extra["contact_scene"][name]), name)
        self.assertTrue(torch.equal(batch.Y, record.Y))
        self.assertTrue(torch.equal(batch.x, record.Y))
        self.assertTrue(torch.equal(batch.E, record.E))
        self.assertTrue(torch.equal(batch.gX, record.gX))
        self.assertTrue(torch.equal(batch.hist_grad, record.hist_grad))
        self.assertTrue(torch.equal(batch.hist_update, record.hist_update))
        self.assertTrue(torch.equal(batch.hist_valid, record.hist_valid))
        self.assertEqual(batch.pairs.count, record.meta.pair_count)
        self.assertFalse(batch.pairs.padded)
        self.assertTrue(torch.isfinite(batch.picard_constant).all())
        # a fresh prepare on the same state gives the same pairs: the stored list matches a re-detection
        self.assertTrue(states.pairs_match(batch.pairs, states.pairs_from_record(record, batch)))
        # drop one stored pair: the restore flags the mismatch and still installs the stored list
        shorter = dataclasses.replace(record)
        shorter.pairs = {k: (v[1:] if k != "token_offsets" else v) for k, v in record.pairs.items()}
        shorter.pairs["token_offsets"] = record.pairs["token_offsets"].clone()
        shorter.pairs["token_offsets"][1:] -= 1
        shorter.pairs["token_offsets"].clamp_(min=0)
        batch2 = states.batch_from_record(record, grids, aug, "cpu")
        self.assertTrue(states.restore_state(step, batch2, shorter))
        self.assertEqual(batch2.pairs.count, record.meta.pair_count - 1)
        batch.release()
        batch2.release()

    def test_pairs_match_and_skip_rule(self):
        """`pairs_match` compares the (sample, kind, partner body, partner face) rows; `skip_state` applies the two
        thresholds of design section 4."""
        _, record = self.captures[0]
        grids, aug = GridCache("cpu"), Augmenter("cpu")
        batch = states.batch_from_record(record, grids, aug, "cpu")
        a = states.pairs_from_record(record, batch)
        b = states.pairs_from_record(record, batch)
        self.assertTrue(states.pairs_match(a, b))
        b.kind[0] += 1
        self.assertFalse(states.pairs_match(a, b))
        batch.release()
        settings = S.ReferenceSettings()
        self.assertTrue(states.skip_state(1e-4, 10.0, 0.0, 0.01, settings))  # too close to x*
        self.assertTrue(states.skip_state(0.1, 0.5, 0.0, 0.01, settings))  # 50 floors of energy left: below 100
        self.assertFalse(states.skip_state(0.1, 10.0, 0.0, 0.01, settings))
        # the floor the rule multiplies is the largest body's, not the sum (2026-10-09)
        material = {"floor": torch.tensor([0.5, 2.0, 1.0])}
        self.assertEqual(states.scene_floor(material), 2.0)


class TestHarvest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = small_cfg()
        cls.tmp = temp_dir()
        cls.drivers = [str(cls.tmp / "epoch_0016.pt"), str(cls.tmp / "best_validation.pt")]
        save_driver(Path(cls.drivers[0]), cls.cfg, seed=1, epoch=16, step_cap=0.05)
        save_driver(Path(cls.drivers[1]), cls.cfg, seed=2, epoch=6, step_cap=0.0275)
        cls.labels = [checkpoint_label(p) for p in cls.drivers]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def harvest(self, out: Path, **kw) -> S.Manifest:
        args = {
            "devices": ["cpu"],
            "scene_indices": [0, 1],
            "steps": STEPS,
            "references": False,
            "cells": CELLS,
            "queries_per_step": QUERIES,
            "spare_steps": 0,
        }
        args.update(kw)
        return states.harvest(self.cfg, self.drivers, out, **args)

    def test_driver_info(self):
        """Read the label, hash, epoch and step cap with its source from a checkpoint file."""
        info = states.driver_info(self.drivers[1])
        self.assertEqual(info.label, self.labels[1])
        self.assertEqual(info.sha256, S.file_sha256(self.drivers[1]))
        self.assertEqual((info.epoch, info.step_cap, info.step_cap_source), (6, 0.0275, "checkpoint"))
        ck = torch.load(self.drivers[1], map_location="cpu", weights_only=False)
        ck.pop("step_cap")
        self.assertEqual(states.step_cap_source(ck, self.cfg, self.drivers[1]), "ramp")
        ck.pop("step_cap_state")
        self.assertEqual(states.step_cap_source(ck, self.cfg, self.drivers[1]), "max_step_size")

    def test_manifest_and_driver_alternation(self):
        """Harvest two scenes without references: the manifest lists both drivers, scene 0 rolled by driver 0 and
        scene 1 by driver 1, one state per harvest step with matching hashes, and the set hash; a second call
        reuses the files."""
        out = self.tmp / "set_a"
        manifest = self.harvest(out)
        self.assertEqual(manifest.set_version, "v2")  # the settings change of 2026-10-09 bumped the set version
        self.assertEqual(manifest.seed, scene_sets.BENCH_SEED)
        self.assertEqual(manifest.device, "cpu")
        self.assertEqual(manifest.torch_version, str(torch.__version__))
        self.assertEqual(manifest.harvest_steps, list(STEPS))
        self.assertEqual(manifest.queries_per_step, QUERIES)
        self.assertEqual(manifest.config, self.cfg.to_dict())
        self.assertEqual([d.label for d in manifest.drivers], self.labels)
        self.assertEqual([d.step_cap for d in manifest.drivers], [0.05, 0.0275])
        self.assertEqual(
            [(e.scene_index, e.driver) for e in manifest.scenes], [(0, self.labels[0]), (1, self.labels[1])]
        )
        self.assertTrue(all(e.truncated_at is None and e.replaced_by is None for e in manifest.scenes))
        self.assertEqual(manifest.scenes[1].config_overrides["pinned_body_fraction"], 0.0)
        self.assertEqual(len(manifest.states), 4)
        self.assertEqual([m.index for m in manifest.states], [0, 1, 2, 3])
        self.assertEqual([(m.scene_index, m.step) for m in manifest.states], [(0, 0), (0, 2), (1, 0), (1, 2)])
        self.assertEqual([m.driver for m in manifest.states], [self.labels[0]] * 2 + [self.labels[1]] * 2)
        self.assertEqual([m.regime for m in manifest.states], ["training"] * 2 + ["collision"] * 2)
        for m in manifest.states:
            self.assertEqual(m.file, f"state_{m.index:04d}.pt")
            self.assertTrue((out / m.file).is_file())
            self.assertIsNone(m.certificate)
            self.assertFalse(m.excluded)
            record = states.load_record(out / m.file)
            self.assertEqual(record.meta.index, m.index)
            self.assertEqual((record.meta.scene_index, record.meta.step), (m.scene_index, m.step))
        self.assertEqual(states.verify_manifest(out), [])
        self.assertEqual(manifest.set_hash, states.set_hash(manifest))
        self.assertEqual(states.load_manifest(out).to_dict(), manifest.to_dict())
        self.assertEqual(manifest.multi_minimum_fraction, dict.fromkeys(S.REGIMES, 0.0))
        # a changed file fails the hash check
        path = out / manifest.states[3].file
        with open(path, "ab") as f:
            f.write(b"\0")
        self.assertEqual(states.verify_manifest(out), [manifest.states[3].file])
        # resume: the raw captures and the other final records are reused, the changed one is rewritten
        before = {m.file: os.path.getmtime(out / m.file) for m in manifest.states[:3]}
        again = self.harvest(out)
        self.assertEqual([m.sha256 for m in again.states[:3]], [m.sha256 for m in manifest.states[:3]])
        self.assertEqual({m.file: os.path.getmtime(out / m.file) for m in again.states[:3]}, before)
        self.assertEqual(states.verify_manifest(out), [])
        self.assertEqual(again.set_hash, states.set_hash(again))  # the rewritten file has a new hash
        self.assertEqual([(m.scene_index, m.step) for m in again.states], [(0, 0), (0, 2), (1, 0), (1, 2)])

    def test_guard_trip_produces_replacement(self):
        """A guard trip at step 2 of scene 0 truncates it there; the next unused scene of its regime stream (32)
        supplies the steps from 2 on with its own driver slot, and the manifest links both entries."""
        calls = []

        def tripping_guard(batch, cfg):
            calls.append(int(batch.manip_step.max()) if batch.manip_step.numel() else 0)
            if cfg.pinned_body_fraction == 0.0:  # the collision scene (1) never trips
                return None
            return "penetration" if int(batch.X.shape[0]) == tripping_guard.N and len(calls) > 2 * QUERIES else None

        tripping_guard.N = None
        scene0 = scene_sets.sample_bench_scene(self.cfg, 0, cells=CELLS)
        grids, aug = GridCache("cpu"), Augmenter("cpu")
        from experiments.lido.runner import scene_batch

        b = scene_batch(scene0, grids, aug, "cpu")
        tripping_guard.N = int(b.X.shape[0])
        b.release()
        out = self.tmp / "set_b"
        with mock.patch.object(states, "guard", tripping_guard):
            manifest = self.harvest(out, steps=(0, 2, 4))
        by_index = {e.scene_index: e for e in manifest.scenes}
        self.assertEqual(sorted(by_index), [0, 1, 32])
        self.assertEqual((by_index[0].truncated_at, by_index[0].replaced_by), (2, 32))
        self.assertEqual(by_index[32].replacement_for, 0)
        self.assertIsNone(by_index[32].truncated_at)
        self.assertEqual((by_index[32].size_class, by_index[32].regime), ("8k", "training"))
        self.assertEqual(by_index[32].driver, self.labels[scene_sets.driver_slot(32)])
        self.assertGreater(by_index[32].bodies, 0)
        rows = [(m.scene_index, m.step) for m in manifest.states]
        self.assertEqual(rows, [(0, 0), (1, 0), (1, 2), (1, 4), (32, 2), (32, 4)])
        self.assertEqual([m.index for m in manifest.states], list(range(6)))
        self.assertEqual(states.verify_manifest(out), [])
        raw = json.loads((out / states.RAW_DIR / "scene_0000.json").read_text())
        self.assertEqual(raw["entry"]["truncated_at"], 2)
        self.assertEqual(sorted(int(k) for k in raw["captures"]), [0])
        # the pure plan: every main scene owns its own continuation chain, the originals are linked
        scenes = [S.SceneEntry(i, "8k", "training", "d", 1000, 2, i) for i in (0, 3, 6, 9)]
        plan = states.replacement_plan(scenes, {3: 60}, scene_sets.HARVEST_STEPS)
        self.assertEqual([e.scene_index for e in plan], [41])  # position 1 of the stream: 32 + 9
        self.assertEqual((plan[0].replacement_for, scenes[1].replaced_by, scenes[1].truncated_at), (3, 41, 60))
        self.assertEqual(states.stream_continuation(0), 32)
        self.assertEqual(states.stream_continuation(9), 32 + 3 * 9)
        self.assertEqual(states.stream_continuation(32), 32 + 4 * 9)  # the second round of scene 0's chain
        self.assertEqual(states.stream_continuation(0, used={32}), 32 + 4 * 9)
        self.assertEqual(states.stream_continuation(1), 33)  # the collision stream at 8k
        self.assertEqual(states.stream_continuation(31), 32 + 7 + 2 * 9)  # 128k collision, position 2 of 3
        for i in range(scene_sets.SCENE_COUNT):
            spec, rspec = scene_sets.scene_spec(i), scene_sets.scene_spec(states.stream_continuation(i))
            self.assertEqual((spec.size_class, spec.regime), (rspec.size_class, rspec.regime))
        self.assertEqual(len({states.stream_continuation(i) for i in range(scene_sets.SCENE_COUNT)}), 32)
        self.assertEqual(states.replacement_plan(scenes, {3: 60}, scene_sets.HARVEST_STEPS), [])  # already replaced
        self.assertEqual(states.replacement_plan(scenes, {6: 300}, scene_sets.HARVEST_STEPS), [])  # nothing missing
        self.assertEqual(scenes[2].truncated_at, 300)

    def test_references_skip_and_drift_guard(self):
        """With a mocked reference solver the records carry `x*`, the certificate and the floors; a state whose first
        candidate is too close to `x*` takes the spare step; the drift guard passes on the set and trips on a
        modified certificate."""
        out = self.tmp / "set_c"
        solves = []

        def fake_solve(batch, settings=None, *, two_start=False, two_start_seed=0, device=None):
            solves.append((two_start, two_start_seed))
            # the first solve of the build is too close to x*: its state is skipped and the spare step is used
            return fake_solution(batch, shift=1e-5 if len(solves) == 1 else 0.01, two_start=two_start)

        with mock.patch.object(reference, "solve_reference", fake_solve):
            manifest = self.harvest(out, references=True, spare_steps=1, two_start_fraction=0.5)
        self.assertEqual(len(manifest.states), 4)
        first = manifest.states[0]
        self.assertEqual((first.scene_index, first.step), (0, 1))  # the spare replaced the skipped step 0
        self.assertFalse(first.excluded)
        self.assertEqual([(m.scene_index, m.step) for m in manifest.states[1:]], [(0, 2), (1, 0), (1, 2)])
        self.assertEqual(len(solves), 5)
        self.assertTrue(all(m.certificate is not None for m in manifest.states))
        self.assertEqual(sum(m.certificate.two_start.checked for m in manifest.states), 2)  # 50 % of each regime
        for m in manifest.states:
            self.assertEqual((m.rho_floor, m.r_floor), (1e-6, 1e-11))
            self.assertAlmostEqual(m.rms_Y_star, 0.01 * 3**0.5, places=6)  # a shift of 0.01 on every axis
            self.assertEqual(m.certificate.status, "converged")
            record = states.load_record(out / m.file)
            self.assertEqual(record.x_star.dtype, torch.float64)
            self.assertEqual(record.load.shape[0], m.pair_count)
            self.assertEqual(record.meta.certificate.Phi_star, m.certificate.Phi_star)
            self.assertLess(m.certificate.Phi_star, m.Phi_Y)
            self.assertEqual(m.Phi_Y_frozen, m.Phi_Y)  # the fake solution's frozen-load Phi(Y) is the stored one
            self.assertTrue(torch.equal(states.reference_load(record, "cpu"), record.load))
            without_load = dataclasses.replace(record, load=None)
            with self.assertRaises(ValueError):
                states.reference_load(without_load, "cpu")  # a reference needs its stored load
        self.assertEqual(manifest.multi_minimum_fraction, dict.fromkeys(S.REGIMES, 0.0))
        self.assertEqual(states.verify_manifest(out), [])
        with (
            mock.patch.object(reference, "build_twin", lambda batch, device=None: batch),
            mock.patch.object(reference, "release_twin", lambda twin: None),
            mock.patch.object(reference, "recheck_reference", fake_recheck),
        ):
            guard = states.drift_guard(out, "cpu")
            self.assertTrue(guard.passed)
            self.assertEqual((guard.checked, guard.failed_states), (4, []))
            self.assertEqual(guard.tolerance, 1e-8)
            self.assertLess(guard.max_Phi_rel, 1e-12)
            self.assertGreater(guard.seconds, 0.0)
            self.assertIn("floor", guard.energy_scale)
            manifest.states[2].certificate.Phi_star += 1e-3
            states.write_manifest(manifest, out)
            guard = states.drift_guard(out, "cpu")
            self.assertFalse(guard.passed)
            self.assertEqual(guard.failed_states, [2])
            self.assertGreater(guard.max_Phi_rel, 1e-8)
        # exclusion flags follow the certificate
        record = states.load_record(out / manifest.states[0].file)
        solution = fake_solution(_batch_of(record), two_start=True)
        solution.certificate.two_start.agree = False
        states.attach_reference(record, solution)
        self.assertEqual((record.meta.excluded, record.meta.exclusion_reason), (True, "multi_minimum"))
        solution.certificate.status = "reference_b"
        states.attach_reference(record, solution)
        self.assertEqual(record.meta.exclusion_reason, "reference_b")
        self.assertEqual(
            states.multi_minimum_fraction(S.Manifest(states=[record.meta, manifest.states[1]])),
            {"training": 0.5, "collision": 0.0, "pinned": 0.0},  # one flagged of the two training states
        )

    def test_resume_keeps_skipped_candidates(self):
        """A candidate whose reference was solved and skipped is saved with its reference and a marker; a build
        resumed after an interruption inside the slot (the final state file missing) keeps it instead of solving it
        again, and the manifest comes out the same."""
        out = self.tmp / "set_d"
        solves = []

        def fake_solve(batch, settings=None, *, two_start=False, two_start_seed=0, device=None):
            solves.append(two_start_seed)
            return fake_solution(batch, shift=1e-5 if len(solves) == 1 else 0.01, two_start=two_start)

        with mock.patch.object(reference, "solve_reference", fake_solve):
            first = self.harvest(out, references=True, spare_steps=1, two_start_fraction=0.0)
        self.assertEqual(len(solves), 5)
        raw = states._raw_dir(out)
        markers = sorted(p.name for p in raw.glob("*" + states.SKIPPED_SUFFIX))
        self.assertEqual(markers, ["scene_0000_step_000.pt" + states.SKIPPED_SUFFIX])
        kept = states.load_record(raw / "scene_0000_step_000.pt")
        self.assertIsNotNone(kept.meta.certificate)  # the skipped capture now carries its reference
        self.assertEqual(kept.x_star.dtype, torch.float64)
        # interrupt inside slot 0: its final record and marker are gone, the skipped candidate's marker stays
        states.record_path(out, 0).unlink()
        (raw / states.STATE_JSON.format(index=0)).unlink()
        solves.clear()

        def fake_solve_resumed(batch, settings=None, *, two_start=False, two_start_seed=0, device=None):
            solves.append(two_start_seed)  # never skips: a re-solve of the kept candidate would be chosen instead
            return fake_solution(batch, shift=0.01, two_start=two_start)

        with mock.patch.object(reference, "solve_reference", fake_solve_resumed):
            second = self.harvest(out, references=True, spare_steps=1, two_start_fraction=0.0)
        self.assertEqual(len(solves), 1)  # only the chosen candidate of slot 0 is solved again
        self.assertEqual(
            [(m.scene_index, m.step, m.excluded) for m in second.states],
            [(m.scene_index, m.step, m.excluded) for m in first.states],
        )
        self.assertEqual((second.states[0].scene_index, second.states[0].step), (0, 1))
        self.assertEqual(states.verify_manifest(out), [])


def _batch_of(record):
    """A restored batch of a record for `fake_solution` (released by the caller's garbage collection)."""
    grids, aug = GridCache("cpu"), Augmenter("cpu")
    batch = states.batch_from_record(record, grids, aug, "cpu")
    states.restore_state(fresh_step(TrainConfig.from_dict(record.config)), batch, record)
    return batch


if __name__ == "__main__":
    unittest.main()
