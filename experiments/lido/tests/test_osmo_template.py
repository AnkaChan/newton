# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The OSMO job template renders to valid YAML and its run script passes `bash -n` for the variants the campaigns
use (a blank line inside the backslash-continued migrate command broke every resume on 2026-10-11)."""

import pathlib
import shutil
import subprocess
import tempfile
import unittest

import jinja2
import yaml

TEMPLATE = pathlib.Path(__file__).resolve().parents[1] / "osmo" / "lido.yaml.j2"


def render(**overrides) -> dict:
    src = TEMPLATE.read_text()
    defaults = yaml.safe_load(src.split("default-values:")[-1])
    text = jinja2.Template(src).render(**dict(defaults, **overrides))
    return yaml.safe_load(text.split("default-values:")[0])


def run_scripts(doc) -> list[str]:
    """Every string under a `command`/`script`/`run` key that looks like a shell script."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                if isinstance(v, str) and "\n" in v and ("set -" in v or "git clone" in v or "LIDO_" in v):
                    found.append(v)
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(doc)
    return found


@unittest.skipIf(shutil.which("bash") is None, "needs bash")
class TestOsmoTemplate(unittest.TestCase):
    VARIANTS = (
        {},
        {"arm": "L2face", "num_gpu": 2, "num_cpu": 16, "memory": 64},
        {"arm": "base", "tag": "60ep", "config_set": "ablation_60ep"},
        {"arm": "base", "tag": "60ep", "config_set": "ablation_60ep", "migrate": "1"},
        {"arm": "no_head", "migrate": "1"},
        {"job": "bench"},
        {"arm": "L3combo", "tag": "combo", "config_set": "ablation_combo", "keep_epochs": "60 100"},
        {"arm": "L3combo", "tag": "combo", "config_set": "ablation_combo", "keep_epochs": "all"},
        {
            "arm": "L3combo",
            "tag": "cool20",
            "config_set": "ablation_combo",
            "init_branch": "osmo/L3combo_s73-combo",
            "init_file": "epoch_0020.pt",
            "args": "--override schedule_start_epoch=20 schedule_epochs=6 max_epochs=25",
        },
    )

    def test_renders_and_scripts_pass_bash_syntax_check(self):
        for overrides in self.VARIANTS:
            doc = render(**overrides)
            scripts = run_scripts(doc)
            self.assertTrue(scripts, f"no run script found for {overrides}")
            for script in scripts:
                with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
                    f.write(script)
                    path = f.name
                res = subprocess.run(["bash", "-n", path], capture_output=True, text=True, check=False)
                self.assertEqual(res.returncode, 0, f"{overrides}: {res.stderr}")
                lines = script.splitlines()
                for i, line in enumerate(lines[:-1]):
                    if line.rstrip().endswith("\\"):
                        self.assertTrue(lines[i + 1].strip(), f"{overrides}: blank line after a continued line {i + 1}")

    def test_osmo_scripts_pass_bash_syntax_check(self):
        """Every shell script next to the template parses (bench_job.sh, push_states.sh, fetch_bench.sh, ...)."""
        for path in sorted(TEMPLATE.parent.glob("*.sh")):
            res = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"{path.name}: {res.stderr}")

    def test_bench_job_calls_the_driver(self):
        doc = render(job="bench", args="--set states_20261012 --runs base_s73-loss --name t")
        self.assertIn("experiments/lido/osmo/bench_job.sh", "".join(run_scripts(doc)))

    def test_keep_epochs_reaches_the_final_report(self):
        doc = render(arm="L3combo", tag="combo", keep_epochs="60 100")
        text = "".join(run_scripts(doc))
        self.assertIn("LIDO_KEEP_EPOCHS", yaml.safe_dump(doc))
        self.assertIn("epoch_%04d.pt", text)

    def test_reports_replace_the_branch_head(self):
        """Repository content rules (2026-10-15): one parentless commit per report, keep_epochs=all refused."""
        text = "".join(run_scripts(render(arm="L3combo", tag="combo", keep_epochs="60 100")))
        self.assertIn("commit-tree", text)
        self.assertIn('"${commit}:refs/heads/${REPORT_BRANCH}"', text)
        self.assertNotIn('"HEAD:refs/heads/${REPORT_BRANCH}"', text)
        self.assertIn("keep_epochs=all is not allowed", text)
        self.assertIn(
            "{{ deploy_key_credential }}".replace("{{ deploy_key_credential }}", "nio_deploy_key"),
            yaml.safe_dump(render()),
        )

    def test_init_branch_starts_from_another_run(self):
        doc = render(arm="L3combo", tag="cool20", init_branch="osmo/L3combo_s73-combo", init_file="epoch_0020.pt")
        text = "".join(run_scripts(doc))
        self.assertIn("LIDO_INIT_BRANCH", yaml.safe_dump(doc))
        self.assertIn("starting from", text)
        self.assertIn("lido-train-L3combo-s73-cool20", yaml.safe_dump(doc))

    def test_tag_and_migrate_shape_the_names(self):
        doc = render(arm="base", tag="60ep", migrate="1")
        text = yaml.safe_dump(doc)
        self.assertIn("lido-train-base-s73-60ep", text)
        self.assertIn("LIDO_TAG", text)
        self.assertIn("-migrated", "".join(run_scripts(doc)))


if __name__ == "__main__":
    unittest.main()
