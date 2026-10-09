# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""`bench.schema`: the JSON round trip of every record that crosses a module boundary of the benchmark."""

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from experiments.lido.bench import schema as S


def certificate(status="converged", agree=True, checked=True) -> S.ReferenceCertificate:
    return S.ReferenceCertificate(
        status=status,
        residual_projected=1e-9,
        residual_raw=2e-9,
        residual_start=0.5,
        active_set_size=3,
        wall_active_count=5,
        load_rounds=4,
        Phi_star=-12.5,
        inverted_Y=0,
        inverted_star=1,
        redetect_fraction=0.99,
        two_start=S.TwoStartCheck(
            checked=checked,
            agree=agree,
            same_active_set=agree,
            both_converged=True,
            distance_cells=1e-8,
            tolerance_cells=1e-7,
        ),
        stage_a_iterations=120,
        stage_b_iterations=17,
        preconditioner="fusion_ks",
        preconditioner_fallbacks=["cudss_block"],
        seconds=31.5,
    )


def state_meta(index: int, cert=True) -> S.StateRecordMeta:
    return S.StateRecordMeta(
        index=index,
        scene_index=index // 6,
        step=(0, 5, 20, 60, 150, 299)[index % 6],
        driver="lido_v8_20261006/epoch_0016" if (index // 6) % 2 == 0 else "lido_v8_20261006/best_validation",
        size_class="8k",
        regime="training",
        file=f"state_{index:04d}.pt",
        sha256="ab" * 32,
        cells=8012,
        bodies=3,
        body_class=["free", "resting", "pinned_held"],
        rho_floor=1e-6,
        r_floor=1e-11,
        Phi_Y=3.5,
        rms_Y_star=0.02,
        pair_count=40,
        certificate=certificate() if cert else None,
    )


def manifest() -> S.Manifest:
    return S.Manifest(
        set_version="v1",
        created_at="2026-10-08T12:00:00+00:00",
        seed=20261008,
        code_commit="b8b0fdad",
        device="NVIDIA L40",
        torch_version="2.11.0+cu128",
        config={"scene_cells": 128000, "seed": 73},
        harvest_steps=[0, 5, 20, 60, 150, 299],
        drivers=[
            S.CheckpointInfo("lido_v8_20261006/epoch_0016", "a/epoch_0016.pt", "01" * 32, 16, 0.05, "checkpoint"),
            S.CheckpointInfo(
                "lido_v8_20261006/best_validation", "a/best_validation.pt", "02" * 32, 6, 0.0275, "report.json"
            ),
        ],
        scenes=[
            S.SceneEntry(
                0, "8k", "training", "lido_v8_20261006/epoch_0016", 8012, 3, 0, truncated_at=150, replaced_by=32
            ),
            S.SceneEntry(
                32,
                "8k",
                "training",
                "lido_v8_20261006/epoch_0016",
                8100,
                4,
                32,
                replacement_for=0,
                config_overrides={"scene_cells": 8000},
            ),
        ],
        states=[state_meta(0), state_meta(1, cert=False)],
        multi_minimum_fraction={"training": 0.0, "collision": 0.08, "pinned": 0.02},
        set_hash="ff" * 32,
    )


def tier_a_state(index: int, failed=False) -> S.TierAStateResult:
    rho = {1: 0.8, 2: 0.6, 4: 0.3, 8: 0.1} if not failed else dict.fromkeys(S.K_VALUES, S.CLIP_MAX)
    return S.TierAStateResult(
        index=index,
        scene_index=index // 6,
        size_class="8k",
        regime="training",
        driver="lido_v8_20261006/epoch_0016",
        rho=rho,
        r=dict(rho),
        nu={k: v * 2 for k, v in rho.items()},
        regression=failed,
        wall_crossing=False,
        failed=failed,
        rho_body=[0.1, None, 0.3],
        body_class=["free", "resting", "pinned_held"],
        Phi_0=3.5,
        Phi_8=1.0 if not failed else float("nan"),
        rms_0=0.02,
        rms_8=0.002,
        seconds=0.3,
    )


def benchmark() -> S.BenchmarkResult:
    states = [tier_a_state(i, failed=(i == 3)) for i in range(6)]
    summary = S.CheckpointSummary(
        pass_name="A1",
        S=-1.0,
        G=0.1,
        digits_above_floor=4.0,
        S_E=-1.2,
        wall_crossing_count=0,
        failed_count=1,
        excluded_count=0,
        failure_count=1,
        class_means={"8k": -1.0, "32k": -1.1, "128k": -0.9},
        regime_means={"training": -1.0, "collision": -0.8, "pinned": -1.2},
        body_median=-0.9,
        body_class_medians={"free": -0.9, "resting": -0.7},
        regression_fraction=1 / 6,
        state_count=6,
        scene_count=1,
        S_ci=S.Interval(-1.1, -0.9, 32, 10_000),
        S_other_driver=-1.02,
        S_own_driver=-0.98,
    )
    passes = {"A1": S.TierAPassResult("A1", S.PASSES["A1"], "learned", states, summary, 61.0)}
    rollout = S.TierBResult(
        300,
        8,
        "learned",
        [
            S.TierBSceneResult(
                0,
                "8k",
                "training",
                300,
                True,
                penetration_max_r=0.4,
                inverted_cells=0,
                edge_ratio_p99=1.1,
                edge_ratio_max=1.3,
                rest_bias_mean=1e-3,
                rest_bias_max=3e-3,
                momentum_drift=1e-5,
                final_metrics={"residual_n": 12.0},
            ),
            S.TierBSceneResult(
                1, "8k", "collision", 42, False, failure_kind="penetration", failure_step=42, penetration_max_r=3.2
            ),
        ],
        survivors=1,
        all_survived=False,
        momentum_drift=1e-5,
    )
    info = S.CheckpointInfo("lido_v8_20261006/epoch_0016", "a/epoch_0016.pt", "01" * 32, 16, 0.05, "checkpoint")
    result = S.CheckpointResult(
        info,
        passes,
        rollout,
        speed={"ms_per_query": 33.0},
        beam=None,
        eligible=False,
        wall_seconds={"A": 600.0},
        raw_dir="out/lido_v8_20261006/epoch_0016",
    )
    paired = S.PairedComparison(
        "a", "b", "S", -0.2, S.Interval(-0.3, -0.1, 32, 10_000), 0.7, 0.01, 32, True, True, False, p_holm=0.02
    )
    return S.BenchmarkResult(
        created_at="2026-10-08T13:00:00+00:00",
        code_commit="b8b0fdad",
        device="NVIDIA L40",
        torch_version="2.11.0+cu128",
        flags={"DETERMINISTIC": True, "COMPILE_MODE": "default", "solver": "auto"},
        manifest_sha256="ee" * 32,
        set_hash="ff" * 32,
        drift_guard=S.DriftGuardResult(True, 216, 1e-12, 3e-12, []),
        R=0.003,
        R_values=[-1.0, -1.001, -0.998],
        minimum_detectable_difference=0.05,
        ranking=["a", "b"],
        eligibility={"a": True, "b": False},
        paired=[paired],
        checkpoints={"a": result},
        bootstrap={"draws": 10_000, "seed": 20261008, "alpha": 0.05},
        wall_seconds=6000.0,
    )


class TestRoundTrip(unittest.TestCase):
    def test_manifest_round_trip(self):
        """Save and load a manifest with nested certificates; the data and the NaN fields come back as written."""
        m = manifest()
        with tempfile.TemporaryDirectory() as d:
            path = m.save(Path(d) / "manifest.json")
            text = path.read_text()
            self.assertNotIn("NaN", text)
            loaded = S.Manifest.load(path)
        self.assertEqual(loaded.to_dict(), m.to_dict())
        self.assertEqual(loaded.schema_version, S.SCHEMA_VERSION)
        self.assertIsInstance(loaded.states[0].certificate, S.ReferenceCertificate)
        self.assertIsInstance(loaded.states[0].certificate.two_start, S.TwoStartCheck)
        self.assertIsNone(loaded.states[1].certificate)
        self.assertEqual(loaded.states[0].Phi_star, -12.5)
        self.assertEqual(loaded.states[0].wall_active_count, 5)
        self.assertIsNone(loaded.states[1].Phi_star)
        self.assertEqual(loaded.scenes[0].replaced_by, 32)
        self.assertEqual(loaded.scenes[1].replacement_for, 0)
        self.assertEqual(loaded.drivers[1].step_cap_source, "report.json")
        self.assertIsInstance(loaded.reference_settings, S.ReferenceSettings)

    def test_tier_a_state_int_keys_and_none_bodies(self):
        """The `K` keys of `rho`, `r`, `nu` survive as integers and a skipped body stays None."""
        s = tier_a_state(0)
        d = json.loads(s.to_json())
        self.assertEqual(list(d["rho"]), ["1", "2", "4", "8"])
        loaded = S.TierAStateResult.from_dict(d)
        self.assertEqual(loaded.rho, s.rho)
        self.assertEqual(list(loaded.nu), list(S.K_VALUES))
        self.assertEqual(loaded.rho_body, [0.1, None, 0.3])
        self.assertEqual(loaded.to_dict(), s.to_dict())

    def test_non_finite_floats(self):
        """A NaN in a plain float field is written as null and read back as NaN; an optional None stays None."""
        s = tier_a_state(3, failed=True)
        self.assertTrue(math.isnan(s.Phi_8))
        d = s.to_dict()
        self.assertIsNone(d["Phi_8"])
        self.assertEqual(d["rho"]["8"], S.CLIP_MAX)
        loaded = S.TierAStateResult.from_dict(d)
        self.assertTrue(math.isnan(loaded.Phi_8))
        self.assertTrue(loaded.failed)
        meta = state_meta(0)
        meta.Phi_Y = float("inf")
        back = S.StateRecordMeta.from_dict(meta.to_dict())
        self.assertTrue(math.isnan(back.Phi_Y))
        self.assertIsNone(back.noise_seed)
        self.assertIsNone(back.certificate.two_start.second_status)

    def test_benchmark_result_round_trip(self):
        """`benchmark.json` round trip: nested checkpoint results, passes by name, the paired matrix, the guard."""
        b = benchmark()
        with tempfile.TemporaryDirectory() as d:
            path = b.save(Path(d) / "benchmark.json")
            loaded = S.BenchmarkResult.load(path)
        self.assertEqual(loaded.to_dict(), b.to_dict())
        self.assertEqual(loaded.schema_version, 1)
        ck = loaded.checkpoints["a"]
        self.assertIsInstance(ck, S.CheckpointResult)
        self.assertIsInstance(ck.passes["A1"], S.TierAPassResult)
        self.assertIsInstance(ck.passes["A1"].summary.S_ci, S.Interval)
        self.assertIsInstance(ck.passes["A1"].states[0], S.TierAStateResult)
        self.assertIsInstance(ck.rollout.scenes[1], S.TierBSceneResult)
        self.assertEqual(ck.rollout.scenes[1].failure_kind, "penetration")
        self.assertIsNone(ck.beam)
        self.assertEqual(ck.speed, {"ms_per_query": 33.0})
        self.assertIsInstance(loaded.paired[0].ci, S.Interval)
        self.assertIsInstance(loaded.drift_guard, S.DriftGuardResult)
        self.assertEqual(loaded.eligibility, {"a": True, "b": False})

    def test_defaults_and_unknown_keys(self):
        """Missing keys take the field defaults; an unknown key raises."""
        d = {
            "index": 0,
            "scene_index": 0,
            "step": 0,
            "driver": "d",
            "size_class": "8k",
            "regime": "training",
            "file": "state_0000.pt",
        }
        meta = S.StateRecordMeta.from_dict(d)
        self.assertEqual(meta.kind, "scene")
        self.assertFalse(meta.excluded)
        self.assertEqual(meta.body_class, [])
        with self.assertRaises(KeyError):
            S.StateRecordMeta.from_dict({**d, "phi_star": 1.0})
        S.Manifest.from_dict({})  # fine: every field has a default
        with self.assertRaises(TypeError):
            S.ReferenceCertificate.from_dict({})  # missing required fields

    def test_certificate_flags(self):
        """`multi_minimum` is set only when the second start ran and disagreed."""
        self.assertFalse(certificate().multi_minimum)
        self.assertTrue(certificate(agree=False).multi_minimum)
        self.assertFalse(certificate(agree=None, checked=False).multi_minimum)
        self.assertIn(certificate().status, S.REFERENCE_STATUSES)

    def test_constants(self):
        """The design's fixed sets: sizes, regimes, body classes, K values, passes, clip."""
        self.assertEqual(S.SIZE_CLASSES, ("8k", "32k", "128k"))
        self.assertEqual(S.REGIMES, ("training", "collision", "pinned"))
        self.assertEqual(S.K_VALUES, (1, 2, 4, 8))
        self.assertEqual(tuple(S.PASSES), ("A1", "A2"))
        self.assertEqual(S.CLIP_MAX, 10.0)
        self.assertEqual(len(S.BODY_CLASSES), 5)
        self.assertEqual(S.ReferenceSettings().load_damping, 0.5)
        self.assertEqual(S.ReferenceSettings().lbfgs_history, 50)
        self.assertEqual(S.ReferenceSettings().newton_iterations, 200)


class TestProvenance(unittest.TestCase):
    def test_file_sha256(self):
        """The file hash equals hashlib's over the same bytes."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.bin"
            path.write_bytes(b"benchmark" * 1000)
            self.assertEqual(S.file_sha256(path), hashlib.sha256(b"benchmark" * 1000).hexdigest())

    def test_code_commit_and_time(self):
        """`code_commit` gives a 40-digit hex string or None; `utc_now` is an ISO timestamp with an offset."""
        commit = S.code_commit()
        if commit is not None:
            self.assertEqual(len(commit), 40)
            int(commit, 16)
        self.assertIn("+00:00", S.utc_now())
        self.assertEqual(S.device_name("cpu"), "cpu")


if __name__ == "__main__":
    unittest.main()
