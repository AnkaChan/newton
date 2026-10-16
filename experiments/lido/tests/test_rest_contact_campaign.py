# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check campaign control with CPU child processes and synthetic reports."""

import dataclasses
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.lido.bench.rest_contact_campaign import (
    CAMPAIGN_GPU_SECONDS,
    FROZEN_COHORTS,
    SCENE_IDS,
    JobPlan,
    close_reservation,
    finalize_job_summary,
    merge_job,
    merge_scenes,
    require_full_selection,
    reserve_job,
    select_candidate,
    shards,
    stage_assets,
    supervise,
)


def plan(job_id="development", stage="quick", variant="C0"):
    """Make explicit synthetic identities without a real job or an approval."""
    return JobPlan(
        job_id=job_id,
        stage=stage,
        variant=variant,
        code_commit="1" * 40,
        assets_commit="2" * 40,
        asset_path="bench/rest_contact_v1/inputs.tar",
        asset_sha256="3" * 64,
        scorer_sha256="4" * 64,
        image="example.invalid/development@sha256:" + "5" * 64,
        initialization_limit_s=300,
        teardown_limit_s=30,
        allocation_bound_review="synthetic fixture only",
        launch_approval="synthetic fixture only",
        bootstrap_sha256="6" * 64,
        job_script_sha256="7" * 64,
        reference_certificate_sha256=None if stage == "reference" else "8" * 64,
    )


def complete_rows(variant="C0"):
    """Keep exact frozen identities in synthetic passing reports."""
    identity = dataclasses.asdict(plan(variant=variant))
    return {
        name: {
            **{
                key: identity[key]
                for key in (
                    "variant",
                    "scorer_sha256",
                    "manifest_sha256",
                    "checkpoint_sha256",
                    "reference_certificate_sha256",
                )
            },
            "scene_id": name,
            "status": "quick_pass",
            "mode": "quick",
            "protocol_kind": "nio",
            "sample_rate_hz": 300,
            "required_steps": 600,
            "completed_steps": 600,
            "completed_physical_steps": 600,
            "completed_queries": 4800,
            "complete": True,
            "body_count": len(body_ids),
            "interface_count": len(interface_ids),
            "relative_trace_count": sum(not edge.endswith("/ground") for edge in interface_ids),
            "body_ids": list(body_ids),
            "interface_ids": list(interface_ids),
            "relative_interface_ids": [edge for edge in interface_ids if not edge.endswith("/ground")],
            "unresolved_prerequisites": [],
            "query_faults": [],
        }
        for name, (body_ids, interface_ids) in FROZEN_COHORTS.items()
    }


def job_report(variant, seconds=1.0):
    """Record successful synthetic processes as well as scene results."""
    success = {"returncode": 0, "timed_out": False, "started": True}
    return merge_job(
        plan(variant, variant=variant),
        complete_rows(variant),
        setup=[success],
        workers=[success] * 4,
        wall_seconds=seconds,
    )


class TestCampaign(unittest.TestCase):
    def test_four_shards_cover_all_scenes_once(self):
        """Give each GPU exactly three scenes without changing their order."""
        groups = shards()
        self.assertEqual(tuple(map(len, groups)), (3, 3, 3, 3))
        self.assertEqual(sorted(name for group in groups for name in group), sorted(SCENE_IDS))
        self.assertEqual(groups[0], ("G01", "G05", "O03"))

    def test_plan_rejects_unpinned_or_wrong_inputs(self):
        """Reject branch names, alternate weights, and unsafe asset paths."""
        for changes in (
            {"code_commit": "main"},
            {"assets_commit": "assets"},
            {"asset_path": "../escape.tar"},
            {"image": "image:latest"},
            {"checkpoint_sha256": "0" * 64},
            {"manifest_sha256": "0" * 64},
            {"initialization_limit_s": -1},
            {"initialization_limit_s": 1200},
            {"launch_approval": ""},
            {"allocation_bound_review": ""},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                dataclasses.replace(plan(), **changes)

    def test_plan_deadline_is_frozen_by_stage(self):
        """Use 20 minutes for quick and 59 minutes for reference or full."""
        self.assertEqual(plan().limit_s, 1200)
        self.assertEqual(plan(stage="full").limit_s, 3540)
        self.assertEqual(plan(stage="reference", variant=None).limit_s, 3540)
        self.assertEqual(plan().reserved_gpu_seconds, 4 * 1200)
        self.assertEqual(plan().execution_limit_s, 870)

    def test_reservations_count_inflight_and_failed_initialization(self):
        """Count allocated failures and reserve every in-flight job against 20 GPU-hours."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.json"
            for index in range(5):
                reserve_job(ledger, plan(str(index), stage="full"))
            # Five full reservations consume 70,800 GPU-seconds; another would exceed 72,000.
            with self.assertRaisesRegex(ValueError, "campaign cap"):
                reserve_job(ledger, plan("over", stage="full"))
            close_reservation(ledger, "0", allocation_seconds=[200.0], evidence="synthetic allocation log")
            reserve_job(ledger, plan("after_failure", stage="full"))
            saved = json.loads(ledger.read_text())
            self.assertEqual(saved["entries"][0]["actual_gpu_seconds"], 800.0)
            self.assertEqual(saved["cap_gpu_seconds"], CAMPAIGN_GPU_SECONDS)

    def test_manual_restart_cost_cannot_disappear(self):
        """Count all reported attempts and keep a budget overrun visible."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.json"
            reserve_job(ledger, plan())
            closed = close_reservation(
                ledger, "development", allocation_seconds=[1000.0, 1000.0], evidence="synthetic two-attempt log"
            )
            self.assertEqual(closed["actual_gpu_seconds"], 8000.0)
            self.assertTrue(closed["reservation_exceeded"])
            with self.assertRaisesRegex(ValueError, "overrun"):
                reserve_job(ledger, plan("later"))

    def test_duplicate_reservation_is_not_a_retry(self):
        """Require a separate reviewed reservation for a new attempt."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.json"
            reserve_job(ledger, plan())
            with self.assertRaisesRegex(ValueError, "already"):
                reserve_job(ledger, plan())

    def test_missing_and_timeout_rows_remain_in_merge(self):
        """Return all 12 rows and never pass a missing scene."""
        rows = complete_rows()
        del rows["G02"]
        rows["O06"].update(status="timeout", complete=False)
        result = merge_scenes(plan(), rows, wall_seconds=1200.0)
        self.assertEqual(tuple(result["scenes"]), SCENE_IDS)
        self.assertEqual(result["scenes"]["G02"]["status"], "missing")
        self.assertEqual(result["scenes"]["O06"]["status"], "timeout")
        self.assertFalse(result["passed"])

    def test_invalid_or_wrong_cohort_is_not_a_candidate(self):
        """Reject a report with a hidden query fault or a changed cohort."""
        for key, value in (("query_faults", ["nonfinite"]), ("body_count", 0)):
            rows = complete_rows()
            rows["G01"][key] = value
            result = merge_scenes(plan(), rows, wall_seconds=1.0)
            self.assertFalse(result["passed"])

    def test_candidate_prefers_simple_change_then_runtime(self):
        """Choose C0 or S0 before CS, and stop if no variant passes."""
        reports = {
            variant: job_report(variant, seconds)
            for variant, seconds in (("B0", 5.0), ("C0", 20.0), ("S0", 10.0), ("CS", 1.0))
        }
        self.assertEqual(select_candidate(reports), "S0")
        reports["S0"]["passed"] = False
        self.assertEqual(select_candidate(reports), "C0")
        reports["C0"]["passed"] = reports["CS"]["passed"] = False
        self.assertIsNone(select_candidate(reports))
        del reports["B0"]
        with self.assertRaises(ValueError):
            select_candidate(reports)

    def test_full_gate_checks_each_scene_and_source_identity(self):
        """Reject a claimed pass with missing evidence and a different full-run revision."""
        reports = {variant: job_report(variant) for variant in ("B0", "C0", "S0", "CS")}
        self.assertEqual(require_full_selection(plan(stage="full"), reports), "C0")
        with self.assertRaisesRegex(ValueError, "differs"):
            require_full_selection(dataclasses.replace(plan(stage="full"), code_commit="9" * 40), reports)
        del reports["C0"]["scenes"]["G01"]
        with self.assertRaises(ValueError):
            select_candidate(reports)
        reports["C0"]["scenes"]["G01"] = {"scene_id": "G01", "status": "timeout", "complete": False}
        self.assertEqual(select_candidate(reports), "S0")
        reports["S0"]["scenes"]["O01"]["complete"] = False
        reports["CS"]["passed"] = False
        self.assertIsNone(select_candidate(reports))
        with self.assertRaisesRegex(ValueError, "not justified"):
            require_full_selection(plan(stage="full", variant="B0"), reports)

    def test_misplaced_cohort_and_mixed_reference_cannot_pass(self):
        """Reject swapped scene rows and mismatched body or certificate identities."""
        for key, value in (
            ("scene_id", "G02"),
            ("body_ids", ["wrong"]),
            ("variant", "S0"),
            ("completed_queries", 4799),
            ("reference_certificate_sha256", "9" * 64),
        ):
            with self.subTest(key=key):
                rows = complete_rows()
                rows["G01"][key] = value
                self.assertFalse(merge_scenes(plan(), rows, wall_seconds=1.0)["passed"])
        reports = {name: job_report(name) for name in ("B0", "C0", "S0", "CS")}
        reports["S0"]["reference_certificate_sha256"] = "9" * 64
        with self.assertRaises(ValueError):
            select_candidate(reports)

    def test_selection_requires_baseline_outcomes_too(self):
        """Do not count a baseline report with no scene or worker evidence as a quick screen."""
        for key in ("scenes", "workers", "setup"):
            with self.subTest(key=key):
                reports = {name: job_report(name) for name in ("B0", "C0", "S0", "CS")}
                del reports["B0"][key]
                with self.assertRaises(ValueError):
                    select_candidate(reports)
        reports = {name: job_report(name) for name in ("B0", "C0", "S0", "CS")}
        reports["B0"].update(setup=[{}], workers=[{}] * 4, passed=False)
        with self.assertRaises(ValueError):
            select_candidate(reports)

    def test_final_output_crossing_deadline_cannot_pass(self):
        """Record a timeout if the final write consumes the remaining budget."""
        from experiments.lido.bench import rest_contact_campaign as campaign

        with tempfile.TemporaryDirectory() as tmp:
            clock = [0.9]
            real_write = campaign._write

            def delayed_write(path, value):
                real_write(path, value)
                clock[0] = 1.01

            output = Path(tmp) / "summary.json"
            with (
                patch.object(campaign, "_write", delayed_write),
                patch.object(campaign.time, "monotonic", lambda: clock[0]),
            ):
                result = finalize_job_summary(output, job_report("C0"), started_s=0.0, deadline_s=1.0)
            self.assertFalse(result["passed"])
            self.assertEqual(result["output_status"], "timeout_final_output")
            saved = json.loads(output.read_text())
            self.assertFalse(saved["passed"])
            self.assertEqual(saved["wall_seconds"], 1.01)
        for status in ("missing", "unreadable", "inputs_not_ready"):
            with self.subTest(status=status):
                reports = {name: job_report(name) for name in ("B0", "C0", "S0", "CS")}
                reports["B0"]["scenes"]["G01"].update(status=status, complete=False)
                with self.assertRaises(ValueError):
                    select_candidate(reports)

    def test_staged_archive_keeps_fixed_bytes_and_blocks_escape(self):
        """Read only the pinned archive and refuse links or paths outside generated inputs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "inputs.tar"
            for name, linked in (
                ("generated/rest_contact_campaign_inputs/development.json", False),
                ("../escape", False),
                ("experiments/lido/step.py", False),
                ("generated/rest_contact_results/development/G01.json", False),
                ("generated/rest_contact_campaign_inputs/link", True),
            ):
                with self.subTest(name=name):
                    with tarfile.open(archive, "w") as stream:
                        member = tarfile.TarInfo(name)
                        if linked:
                            member.type, member.linkname = tarfile.SYMTYPE, "/tmp/elsewhere"
                        else:
                            member.size = 2
                        stream.addfile(member, None if linked else io.BytesIO(b"{}"))
                    pinned = dataclasses.replace(plan(), asset_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
                    if name.endswith("development.json"):
                        stage_assets(archive, root / "repo", pinned)
                        self.assertEqual((root / "repo" / name).read_bytes(), b"{}")
                        with self.assertRaisesRegex(ValueError, "hash differs"):
                            stage_assets(archive, root / "repo", plan())
                    else:
                        with self.assertRaisesRegex(ValueError, "unsafe"):
                            stage_assets(archive, root / "repo", pinned)

    def test_worker_failure_cannot_reuse_a_completed_result(self):
        """Reject apparent scene passes when a worker did not finish this job."""
        success = {"returncode": 0, "timed_out": False, "started": True}
        failure = {"returncode": 1, "timed_out": False, "started": True}
        result = merge_job(
            plan(), complete_rows(), setup=[success], workers=[success, success, failure, success], wall_seconds=1.0
        )
        self.assertFalse(result["passed"])
        self.assertFalse(result["execution_complete"])

    def test_supervisor_counts_prior_setup_and_kills_process_group(self):
        """Kill a stalled child and its grandchild before the shared hard deadline."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pid_file = root / "grandchild.pid"
            program = (
                "import pathlib,subprocess,sys,time; "
                "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
                "pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(30)"
            )
            started = time.monotonic() - 0.4
            result = supervise(
                [[sys.executable, "-c", program, str(pid_file)]],
                started_s=started,
                limit_s=1.0,
                output_reserve_s=0.1,
                log_dir=root,
            )
            self.assertTrue(result[0]["timed_out"])
            self.assertLess(time.monotonic() - started, 1.5)
            self.assertTrue(pid_file.exists())
            pid = int(pid_file.read_text())
            status_file = Path(f"/proc/{pid}/stat")
            if status_file.exists():
                self.assertEqual(status_file.read_text().split()[2], "Z")

    def test_expired_setup_starts_no_child(self):
        """Do not reset the clock when setup already consumed the deadline."""
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "started"
            result = supervise(
                [[sys.executable, "-c", "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()", str(marker)]],
                started_s=time.monotonic() - 2.0,
                limit_s=1.0,
                output_reserve_s=0.1,
                log_dir=Path(tmp),
            )
            self.assertFalse(marker.exists())
            self.assertTrue(result[0]["timed_out"])

    def test_independent_watchdog_stops_a_blocked_supervisor(self):
        """Kill the controller and its registered worker even when the controller stops polling."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = (
                "import json,os,pathlib,subprocess,sys,time; "
                "root=pathlib.Path(sys.argv[1]); "
                "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True); "
                "(root/'groups.json').write_text(json.dumps([child.pid])); "
                "subprocess.Popen([sys.executable,'-m','experiments.lido.bench.rest_contact_campaign','watchdog',"
                "str(root/'groups.json'),str(root/'done'),str(os.getpid()),str(time.monotonic()+0.4)],start_new_session=True); "
                "time.sleep(30)"
            )
            process = subprocess.Popen([sys.executable, "-c", script, str(root)], start_new_session=True)
            try:
                self.assertEqual(process.wait(timeout=3), -9)
                pid = json.loads((root / "groups.json").read_text())[0]
                status = Path(f"/proc/{pid}/stat")
                if status.exists():
                    self.assertEqual(status.read_text().split()[2], "Z")
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, 9)
                    process.wait(timeout=1)


if __name__ == "__main__":
    unittest.main()
