# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Summary page of every LIDO ablation, grouped by the option tested, with a verdict per option (Anka, 2026-10-15).

    python -m experiments.lido.ablation_summary [--out generated/ablation_summary_20261015]
        [--publish-slug lido-ablation-summary-20261015]

Writes `<out>/index.html` and prints the same document as Markdown. Every score comes from the benchmark result
files listed in SOURCES, every arm definition from the config files of its set compared with the set's base config,
and the 20- and 60-epoch validation metrics from the results document. The only typed numbers are the cost factors
of the plan document (COST_PER_UPDATE). The option explanations and the caveats are written by hand; the differences
between arms and their grades (noise, weak, clear) are computed from the files.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import html
import itertools
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "generated/benchmark_20261012"
CONFIGS = ROOT / "experiments/lido/configs"
DOCS = ROOT / "experiments/lido/docs"
DATE = "2026-10-15"
SEED = 73

SOURCES = {
    "A_local": BENCH / "scores/benchmark.json",
    "A_osmo_finals": BENCH / "osmo_finals/benchmark.json",
    "A_osmo_test": BENCH / "osmo_test/test-20261013/benchmark.json",
    "A_osmo_bests": BENCH / "osmo_bests/benchmark.json",
    "B_loss": BENCH / "loss2/loss2-20261015/benchmark.json",
    "C_points": BENCH / "combo_curve/points.json",
    "plan": DOCS / "ablation_plan_20261009.md",
    "results": DOCS / "ablation_results_20261010.md",
}

# The noise rule of the verdicts (S units): same-network reruns differ by about 0.02; the benchmark's minimum
# detectable difference is about 0.04.
NOISE = 0.02
WEAK = 0.04

# Cost of one training update relative to the baseline, from `ablation_plan_20261009.md` ("The arms" table; the
# profile of 2026-10-08). Documented values, not measurements of this page.
COST_PER_UPDATE = {
    "base": 1.0,
    "heads12": 1.04,
    "L1face": 0.6,
    "L2face": 0.9,
    "L3face": 1.2,
    "L2ring1": 1.9,
    "L3ring1": 2.8,
    "L1ring2": 3.5,
    "L2ring2": 7.0,
    "scaled": 1.0,
    "nopenalty": 1.0,
    "no_translation": 0.95,
    "edge48": 0.75,
    "w128": 0.6,
    "w256": 1.7,
    "contact_add": 1.0,
}

# Values that the configs of 2026-10-09 to 10-13 leave out, as the trainer of that time filled them in
# (`config.py` comments: a checkpoint without the key is "fusion" / "squash" / "absolute" / "contact").
OLD_DEFAULTS = {
    "num_layers": 1,
    "context_window": "ring1",
    "contact_fusion": "concat",
    "contact_pooling": "meanmax",
    "gradient_input": "fusion",
    "loss_form": "energy",
    "loss_scale": "before",
    "loss_floor_scale": 1.0,
    "loss_body_weight": "mean",
    "bounded_increase": True,
    "global_norm_source": "pooled",
    "static_scene_fraction": 0.0,
}
VALUE_NOTES = {
    ("context_window", "face"): "7 cells",
    ("context_window", "ring1"): "27 cells",
    ("context_window", "ring2"): "125 cells",
}


@dataclasses.dataclass(frozen=True)
class Score:
    S: float
    residual: float
    survivors: int | None
    scenes: int
    epoch: int | None
    energy: float | None = None

    @property
    def surv(self) -> str:
        return "-" if self.survivors is None else f"{self.survivors}/{self.scenes}"


@dataclasses.dataclass
class Row:
    name: str
    run: str
    config: str
    cells: list[str]
    best: bool = False


@dataclasses.dataclass
class Table:
    caption: str
    headers: list[str]
    rows: list[Row]
    first_headers: list[str] = dataclasses.field(default_factory=lambda: ["Arm", "Run"])


@dataclasses.dataclass
class Section:
    title: str
    explanation: list[str]
    tables: list[Table]
    verdict: list[str]  # the first entry is the verdict, the others are notes; a list when there is no table


# ----------------------------------------------------------------------------------------------------------------
# Reading the files


def load_benchmark(path: Path) -> tuple[dict[str, Score], float | None]:
    data = json.loads(path.read_text())
    out = {}
    for label, ck in data["checkpoints"].items():
        s = ck["passes"]["A1"]["summary"]
        rollout = ck.get("rollout") or {}
        out[label] = Score(
            S=s["S"],
            residual=s["residual_n_8"],
            survivors=rollout.get("survivors"),
            scenes=len(rollout.get("scenes") or []),
            epoch=ck["checkpoint"].get("epoch"),
            energy=s.get("energy_change_8"),
        )
    return out, data.get("minimum_detectable_difference")


def by_arm(scores: dict[str, Score], kind: str) -> dict[str, Score]:
    """`<arm>_s73-<tag>/<kind>` -> arm."""
    return {label.partition("_s73")[0]: s for label, s in scores.items() if label.endswith("/" + kind)}


def load_points(path: Path) -> dict[tuple[str, int], dict[str, Score]]:
    out = {}
    for p in json.loads(path.read_text()):
        entry = {}
        for kind in ("raw", "cooled"):
            v = p.get(kind)
            if v:
                entry[kind] = Score(
                    S=v["S"],
                    residual=v["residual_8"],
                    survivors=v["survivors"][0],
                    scenes=v["survivors"][1],
                    epoch=p["epoch"] + (5 if kind == "cooled" else 0),
                    energy=v.get("energy_change_8"),
                )
        out[(p["run"], p["epoch"])] = entry
    return out


def load_validation_table(doc: Path, heading: str) -> dict[str, tuple[str, str]]:
    """Arm -> (GPUs, median of the last five validation metrics in N) of one wave table of the results document."""
    out, active = {}, False
    for line in doc.read_text().splitlines():
        if line.startswith("## "):
            active = line.startswith(heading)
            continue
        if active and line.startswith("| `"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            arm = re.match(r"`([^`]+)`", cells[0]).group(1)
            out[arm] = (cells[1], cells[3])
    return out


def full_config(set_dir: str, base: str, arm: str | None) -> dict:
    cfg = json.loads((CONFIGS / set_dir / base).read_text())
    if arm is not None:
        cfg.update(json.loads((CONFIGS / set_dir / f"{arm}_s{SEED}.json").read_text()))
    return {**OLD_DEFAULTS, **cfg}


def config_text(cfg: dict, keys: list[str]) -> str:
    parts = []
    for k in keys:
        v = cfg[k]
        note = VALUE_NOTES.get((k, v))
        parts.append(f"`{k}` {v}" + (f" ({note})" if note else ""))
    return "; ".join(parts)


# ----------------------------------------------------------------------------------------------------------------
# Comparing


def grade(delta: float) -> str:
    a = abs(delta)
    if a < NOISE:
        return "noise"
    if a <= WEAK:
        return "weak"
    return "clear"


def beats(name_a: str, a: Score, name_b: str, b: Score) -> str:
    """One clause without a final period: who is better by how much in S, graded by the noise rule."""
    d = b.S - a.S
    if grade(d) == "noise":
        return f"{name_a} and {name_b} tie: {fmt_err(a.S)} against {fmt_err(b.S)} of the error left (noise)"
    better, worse = (name_a, name_b) if d > 0 else (name_b, name_a)
    bs, ws = (a.S, b.S) if d > 0 else (b.S, a.S)
    return f"{better} beats {worse}: {fmt_err(bs)} against {fmt_err(ws)} of the error left ({grade(d)}, {rel(d):.0f} % less)"


def fmt(x: float | None, digits: int = 3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def pct(S: float | None) -> float | None:
    """Error left after 8 queries in percent: 100 * 10^S (Anka, 2026-10-16: never show S itself)."""
    return None if S is None else 100.0 * 10.0**S


def fmt_err(S: float | None) -> str:
    """'6.3 %' for S = -1.2: the share of the starting error left after 8 queries."""
    return "-" if S is None else f"{pct(S):.1f} %"


def rel(d: float) -> float:
    """A difference d in S as a change of the error left, in percent of the value: 100 (1 - 10^-|d|)."""
    return 100.0 * (1.0 - 10.0 ** (-abs(d)))


def fmt_change(d: float | None) -> str:
    """A signed change of the error left in percent of the value, for a change d in S: '-8.8 %' means less error."""
    return "-" if d is None else f"{'-' if d < 0 else '+'}{rel(d):.1f} %"


def fmt_diff(d: float | None) -> str:
    """'8.8 % of the value' for a difference of 0.04 in S."""
    return "-" if d is None else f"{rel(d):.1f} % of the value"


def mark_best(rows: list[Row], column: int, group: int | None = None) -> None:
    """Bold the lowest error left (the winning arm) among the rows that carry a number in `column`, per group column."""
    groups: dict[str, list[tuple[float, Row]]] = {}
    for r in rows:
        m = re.fullmatch(r"(-?\d+\.\d+)( %)?", r.cells[column])
        if m:
            groups.setdefault("" if group is None else r.cells[group], []).append((float(m.group(1)), r))
    for scored in groups.values():
        if len(scored) > 1:
            min(scored, key=lambda t: t[0])[1].best = True


# ----------------------------------------------------------------------------------------------------------------
# The document


class Data:
    def __init__(self):
        self.local, self.mdd_local = load_benchmark(SOURCES["A_local"])
        self.finals = by_arm(self.local, "latest")
        self.bests = by_arm(self.local, "best_validation")
        osmo_finals, self.mdd_osmo_finals = load_benchmark(SOURCES["A_osmo_finals"])
        osmo_test, self.mdd_osmo_test = load_benchmark(SOURCES["A_osmo_test"])
        osmo_bests, self.mdd_osmo_bests = load_benchmark(SOURCES["A_osmo_bests"])
        self.osmo: dict[str, list[tuple[Score, str]]] = {}
        for scores, job in ((osmo_finals, "finals job"), (osmo_test, "test job")):
            for arm, s in by_arm(scores, "latest").items():
                self.osmo.setdefault(arm, []).append((s, job))
        self.osmo_bests = by_arm(osmo_bests, "best_validation")
        loss, self.mdd_loss = load_benchmark(SOURCES["B_loss"])
        self.loss = by_arm(loss, "latest")
        self.points = load_points(SOURCES["C_points"])
        self.wave1 = load_validation_table(SOURCES["results"], "## Wave 1")
        self.wave2 = load_validation_table(SOURCES["results"], "## Wave 2")

    # set A
    def a_row(self, arm: str, name: str, keys: list[str]) -> Row:
        s = self.finals[arm]
        cfg = full_config("ablation_60ep", f"base_s{SEED}.json", None if arm == "base" else arm)
        cross = "; ".join(f"{fmt_err(o.S)} ({o.surv}, {job})" for o, job in self.osmo.get(arm, [])) or "-"
        cells = [fmt_err(s.S), f"{s.residual:.0f}", s.surv, f"{s.epoch}, cosine", f"{COST_PER_UPDATE[arm]:g}", cross]
        return Row(name, f"{arm}_s{SEED}-60ep", config_text(cfg, keys), cells)

    def a_table(self, caption: str, arms: list[tuple[str, str]], keys: list[str]) -> Table:
        rows = [self.a_row(arm, name, keys) for arm, name in arms]
        mark_best(rows, 0)
        return Table(caption, A_HEADERS, rows)

    # set B
    def b_row(self, arm: str, name: str, keys: list[str]) -> Row:
        s = self.loss[arm]
        cfg = full_config("ablation_loss", f"base_s{SEED}.json", None if arm == "base" else arm)
        cells = [fmt_err(s.S), f"{s.residual:.0f}", s.surv, f"{s.epoch}, cosine"]
        return Row(name, f"{arm}_s{SEED}-loss2", config_text(cfg, keys), cells)

    def b_table(self, caption: str, arms: list[tuple[str, str]], keys: list[str]) -> Table:
        rows = [self.b_row(arm, name, keys) for arm, name in arms]
        mark_best(rows, 0)
        return Table(caption, B_HEADERS, rows)

    # set C
    def c_point(self, run: str, epoch: int, kind: str = "cooled") -> Score:
        return self.points[(run, epoch)][kind]

    def c_row(self, run: str, epoch: int, name: str, keys: list[str], config_override: str | None = None) -> Row:
        p = self.points[(run, epoch)]
        cooled, raw = p.get("cooled"), p.get("raw")
        arm = run.partition("_s73")[0]
        cfg = full_config("ablation_combo", f"L2combo_s{SEED}.json", None if arm == "L2combo" else arm)
        cells = [
            f"{epoch} (+5)" if cooled else str(epoch),
            fmt_err(cooled.S) if cooled else "-",
            f"{cooled.residual:.0f}" if cooled else "-",
            cooled.surv if cooled else "-",
            fmt_err(raw.S) if raw else "-",
            raw.surv if raw else "-",
        ]
        return Row(name, run, config_override or config_text(cfg, keys), cells)

    def c_table(self, caption: str, runs: list[tuple[str, int, str]], keys: list[str], overrides=None) -> Table:
        overrides = overrides or {}
        rows = [self.c_row(run, epoch, name, keys, overrides.get(run)) for run, epoch, name in runs]
        mark_best(rows, 1, group=0)
        return Table(caption, C_HEADERS, rows)


A_HEADERS = [
    "Error left after 8 queries (%)",
    "Residual after 8 queries (N)",
    "Rollouts survived",
    "Epochs, schedule",
    "Cost per update vs baseline",
    "Error left on the cluster (%; survivors, job)",
]
B_HEADERS = ["Error left after 8 queries (%)", "Residual after 8 queries (N)", "Rollouts survived", "Epochs, schedule"]
C_HEADERS = [
    "Epoch (cooled copy: +5)",
    "Error left, cooled (%)",
    "Residual after 8 queries, cooled (N)",
    "Rollouts survived, cooled",
    "Error left, raw (%)",
    "Rollouts survived, raw",
]
C_SCHEDULE = "Constant learning rate 1.4e-4; the cooled copy lowers it to 1e-6 over 5 more epochs."

COMBO = "L2combo_s73-comboall"
COMBO_CONTACT = "L2combo_s73"
L3 = "L3combo_s73-comboall"
NOSTATIC = "L2combo_nostatic_s73-comboall"
UNIT = "L2combo_unitdir_s73-comboall"
CELLNORM = "L2combo_cell_norm_s73-comboall"
GNORM = "L2combo_globalnorm_s73-comboall"
GNORM_T = "L2combo_globalnorm_trans_s73-comboall"
GNORM_Q = "L2combo_globalnorm_query_slots_s73-comboall"
SLOTS4 = "L2combo_contact_query_slots4_s73-comboall"
SLOTS8 = "L2combo_contact_query_slots8_s73-comboall"
CAPLESS_RUNS = {CELLNORM, GNORM, GNORM_T, GNORM_Q}

ARM_NAMES = {
    "base": "1 attention layer, ring-1 neighbourhood of 27 cells (the v8 baseline)",
    "L2ring1": "2 attention layers, ring-1 neighbourhood of 27 cells",
    "L3ring1": "3 attention layers, ring-1 neighbourhood of 27 cells",
    "L1face": "1 attention layer, face neighbourhood of 7 cells",
    "L2face": "2 attention layers, face neighbourhood of 7 cells",
    "L3face": "3 attention layers, face neighbourhood of 7 cells",
    "L1ring2": "1 attention layer, ring-2 neighbourhood of 125 cells",
    "L2ring2": "2 attention layers, ring-2 neighbourhood of 125 cells",
    "w128": "width 128 with 4 heads of 32 (half the parameters)",
    "w256": "width 256 with 8 heads of 32 (1.7 times the parameters)",
    "edge48": "edge code width 48",
    "heads12": "12 attention heads of 16 values",
    "contact_add": "contact vector added to the encoded cell code",
    "nopenalty": "energy-increase penalty weight 0",
    "scaled": "learned translation in the scaled mode",
    "no_translation": "no learned translation (Newton step on the centre of mass)",
}
RUN_NAMES = {
    COMBO: "2-layer combination, squash with step cap, translation reads all cells",
    COMBO_CONTACT: "2-layer combination, squash with step cap, translation reads contact cells",
    L3: "3-layer combination, squash with step cap",
    NOSTATIC: "2-layer combination without static scenes",
    UNIT: "2-layer combination, unit direction with step cap",
    CELLNORM: "2-layer combination, capless per-cell norm",
    GNORM: "2-layer combination, capless global norm (pooled source)",
    GNORM_T: "2-layer combination, capless global norm (translation source)",
    GNORM_Q: "2 layers, capless global step length read by 4 learned query slots over the body (constant rate, cooled copies)",
    SLOTS4: "2-layer combination, contact pooling by 4 query slots",
    SLOTS8: "2-layer combination, contact pooling by 8 query slots",
}


def legend(d: Data) -> list[Section]:
    machine_rows, diffs = [], []
    for arm, local in sorted(d.finals.items()):
        for o, job in d.osmo.get(arm, []):
            diffs.append(abs(o.S - local.S))
            cells = [fmt_err(local.S), local.surv, fmt_err(o.S), o.surv, fmt_diff(abs(o.S - local.S))]
            machine_rows.append(Row(ARM_NAMES[arm], f"{arm}_s{SEED}-60ep ({job})", "", cells))
    return [
        Section(
            "How to read the numbers",
            [
                f"Date: {DATE}. Every network is scored by the reference-free benchmark of 2026-10-12 on the same "
                "192 shared states from 35 scenes of 8k, 32k and 128k cells (states are snapshots of running "
                "simulations). A query is one pass of the network that corrects the mesh; the benchmark runs 8 "
                "queries on each state.",
                "Error left after 8 queries (the headline), in percent: the force residual is the out-of-balance force on the "
                "free mesh corners, in newtons (a settled state has none). The benchmark takes, per state, the ratio of "
                "the residual after 8 queries to the residual at the start, averages log10 of it per size class and over "
                "the classes, and the page shows 100 x 10^that: the share of the starting error that is left. 6.3 % "
                "means the network removed 93.7 % of the error in 8 queries. Lower is better.",
                "Residual (N): the mean force residual in newtons after 8 queries over the same states. It follows "
                "the error left but weighs the large, stiff states more, so two networks can swap order between the two."
                "Rollouts survived: 12 scenes of 8k cells are simulated for 300 steps with 8 queries per step; the "
                "count is how many finished without an explosion (an edge stretched above 10 times its rest "
                "length, a residual above 1e6 N, or a non-finite number). Penetration is reported but not counted "
                "as a failure. The count is noisy: the same network differs by up to 2 scenes between machines "
                "(table below).",
                "Epochs and schedule: an epoch is 96 training scenes of 32,000 cells, about 9,000 updates on 4 "
                "GPUs. 'Cosine' means the learning rate falls from 1.4e-4 to 1e-6 along a cosine curve over the "
                "run's 60 epochs, then the run ends. 'Constant + cooldown' means the rate stays at 1.4e-4 and the "
                "run never stops; every 20 epochs a copy of the network trains 5 more epochs while the rate falls "
                "to 1e-6. 'Raw' is the network at the constant rate; 'cooled' is that copy (its epoch is 20 + 5, "
                "40 + 5, ...). A raw checkpoint is noisy, so the cooled network is the one to read; the raw value "
                "is shown for information.",
                f"Seeds: every run uses seed {SEED} and there is one run per arm. All results on this page are "
                "single-seed. A second seed was never trained, so a difference inside the noise band can be luck.",
                f"Noise rule of the verdicts: reruns of the same network on another machine differ by about "
                f"{rel(NOISE):.0f} % of the value (table below), and the benchmark's own minimum detectable difference is "
                f"{rel(min(d.mdd_loss, d.mdd_osmo_finals)):.0f} to {rel(d.mdd_local):.0f} % of the value depending on "
                f"the set. A difference below {rel(NOISE):.0f} % of the value is called 'noise', {rel(NOISE):.0f} to "
                f"{rel(WEAK):.0f} % 'weak', above {rel(WEAK):.0f} % 'clear'. In the tables the arm with the least error "
                "left is in bold (per epoch in the set C tables).",
                "Three benchmark sets, not comparable with each other. Set A: the 16 arms of the 2026-10-09 "
                "ablation (the v8 baseline; the network's input gradient comes through the fusion solve; the "
                "translation module reads the contact cells; 60 epochs cosine). Set B: the 10 loss arms "
                "(local-mode input gradient, translation module reads all cells; 60 epochs cosine). Set C: the "
                "combination runs (2 attention layers, contact vector added, local gradient, all-cells "
                "translation, 10 percent static scenes; constant learning rate with cooled copies every 20 "
                "epochs). A difference is read only within one set, and only between arms with the same "
                "epochs and schedule.",
            ],
            [
                Table(
                    "Same network, two machines (set A finals: development VM against the OSMO cluster). "
                    f"Mean difference {rel(sum(diffs) / len(diffs)):.1f} % of the value, largest {rel(max(diffs)):.1f} %.",
                    [
                        "Error left (VM, %)",
                        "Survived (VM)",
                        "Error left (cluster, %)",
                        "Survived (cluster)",
                        "Difference",
                    ],
                    machine_rows,
                )
            ],
            [],
        )
    ]


def sections(d: Data) -> list[Section]:
    f, c, L = d.finals, d.loss, d.c_point
    out = []

    # 1 layers -----------------------------------------------------------------------------------------------
    keys = ["num_layers", "context_window"]
    out.append(
        Section(
            "Number of attention layers",
            [
                "The network is a transformer over the cells of the mesh: every cell is a token (a vector of 192 "
                "numbers), and an attention layer lets each cell read the cells of its neighbourhood and update its "
                "own vector. The v8 network had one layer. A second or third layer lets information travel further "
                "(two layers reach the neighbours of the neighbours) and refines the answer, at about 90 percent of "
                "an update's cost per extra layer. Tested at the three neighbourhood sizes (set A, 60 epochs cosine) "
                "and inside the combination runs (set C, 2 against 3 layers).",
            ],
            [
                d.a_table(
                    "Set A, ring-1 neighbourhood (27 cells)",
                    [("base", ARM_NAMES["base"]), ("L2ring1", ARM_NAMES["L2ring1"]), ("L3ring1", ARM_NAMES["L3ring1"])],
                    keys,
                ),
                d.a_table(
                    "Set A, face neighbourhood (7 cells)",
                    [("L1face", ARM_NAMES["L1face"]), ("L2face", ARM_NAMES["L2face"]), ("L3face", ARM_NAMES["L3face"])],
                    keys,
                ),
                d.a_table(
                    "Set A, ring-2 neighbourhood (125 cells; 8 GPUs per run instead of 4)",
                    [("L1ring2", ARM_NAMES["L1ring2"]), ("L2ring2", ARM_NAMES["L2ring2"])],
                    keys,
                ),
                d.c_table(
                    "Set C, the combination with 2 and 3 layers (cooled copies). " + C_SCHEDULE,
                    [
                        (COMBO, 20, "2 attention layers, combination"),
                        (L3, 20, "3 attention layers, combination"),
                        (COMBO, 40, "2 attention layers, combination"),
                        (L3, 40, "3 attention layers, combination"),
                        (L3, 60, "3 attention layers, combination (no 2-layer point at 60 yet)"),
                    ],
                    ["num_layers"],
                ),
            ],
            [
                "Winner: 3 layers; 2 layers are the best value. Set A at ring 1: "
                + beats("3 layers", f["L3ring1"], "1 layer", f["base"])
                + "; "
                + beats("2 layers", f["L2ring1"], "1 layer", f["base"])
                + "; "
                + beats("3 layers", f["L3ring1"], "2 layers", f["L2ring1"])
                + ". Set C (cooled, same epochs): "
                + beats("3 layers", L(L3, 20), "2 layers", L(COMBO, 20))
                + " at epoch 20, and "
                + beats("3 layers", L(L3, 40), "2 layers", L(COMBO, 40))
                + " at epoch 40.",
                f"Single seed. The 3-layer ring-1 network survived {f['L3ring1'].surv} rollouts against "
                f"{f['base'].surv} for the baseline on the VM (survival is noisy by 2 scenes). The results document "
                "notes that a 2- or 3-layer network reaches the baseline's 8-query residual in 4 queries. Cost per "
                "update: 1.9 (2 layers) and 2.8 (3 layers) times the baseline. At the face neighbourhood the effect "
                "is not monotone: "
                + beats("2 layers", f["L2face"], "1 layer", f["L1face"])
                + ", while "
                + beats("3 layers", f["L3face"], "1 layer", f["L1face"])
                + ".",
            ],
        )
    )

    # 2 context window -------------------------------------------------------------------------------------
    out.append(
        Section(
            "Attention neighbourhood (context window)",
            [
                "Which cells a cell reads in an attention layer. 'Face': the 6 cells that share a face with it (7 "
                "with itself). 'Ring 1': the 3x3x3 block of 27 cells around it (every run up to v8). 'Ring 2': the "
                "5x5x5 block of 125 cells. A wider window sees further in one layer but has more edges to compute: "
                "ring 2 costs about 3.5 times a baseline update and needed 8 GPUs per run. Set A, 60 epochs cosine.",
            ],
            [
                d.a_table(
                    "Set A, 1 attention layer",
                    [("L1face", ARM_NAMES["L1face"]), ("base", ARM_NAMES["base"]), ("L1ring2", ARM_NAMES["L1ring2"])],
                    keys,
                ),
                d.a_table(
                    "Set A, 2 attention layers",
                    [
                        ("L2face", ARM_NAMES["L2face"]),
                        ("L2ring1", ARM_NAMES["L2ring1"]),
                        ("L2ring2", ARM_NAMES["L2ring2"]),
                    ],
                    keys,
                ),
                d.a_table(
                    "Set A, 3 attention layers (no ring-2 run)",
                    [("L3face", ARM_NAMES["L3face"]), ("L3ring1", ARM_NAMES["L3ring1"])],
                    keys,
                ),
            ],
            [
                "Winner: ring 1 (27 cells). Against the face window: "
                + beats("ring 1", f["base"], "face", f["L1face"])
                + " (1 layer); "
                + beats("ring 1", f["L2ring1"], "face", f["L2face"])
                + " (2 layers); "
                + beats("ring 1", f["L3ring1"], "face", f["L3face"])
                + " (3 layers). Against ring 2: "
                + beats("ring 2", f["L1ring2"], "ring 1", f["base"])
                + " (1 layer); "
                + beats("ring 2", f["L2ring2"], "ring 1", f["L2ring1"])
                + " (2 layers), at 3.5 to 7 times the cost per update and 8 GPUs. Ring 2 with 2 layers equals ring 1 "
                "with 3 layers ("
                + beats("ring 2 with 2 layers", f["L2ring2"], "ring 1 with 3 layers", f["L3ring1"])
                + ") for about 2.5 times the GPU time. Single seed.",
            ],
        )
    )

    # 3 width ------------------------------------------------------------------------------------------------
    out.append(
        Section(
            "Network width",
            [
                "The width is the number of values in each cell's token (the vector the attention layers work on). "
                "The baseline is 192 with 6 attention heads; the 128 arm has 4 heads and about half the parameters "
                "(0.96 million against 2.0 million, translation module included); the 256 arm has 8 heads and 3.4 "
                "million parameters. Each head keeps 32 values, so the arms change the head count too. Set A, 60 "
                "epochs cosine.",
            ],
            [
                d.a_table(
                    "Set A",
                    [
                        ("w128", ARM_NAMES["w128"]),
                        ("base", "width 192 with 6 heads of 32 (baseline)"),
                        ("w256", ARM_NAMES["w256"]),
                    ],
                    ["hidden_dim", "num_heads"],
                )
            ],
            [
                "Winner: 128 or 192 (a tie); 256 loses. "
                + beats("width 128", f["w128"], "width 192", f["base"])
                + "; "
                + beats("width 192", f["base"], "width 256", f["w256"])
                + ". Width 128 costs 0.6 of a baseline update, so at this training budget the smaller network is "
                "the better value; 256 costs 1.7 and is clearly worse. Single seed.",
            ],
        )
    )

    # 4 edge width -------------------------------------------------------------------------------------------
    out.append(
        Section(
            "Edge code width",
            [
                "Every pair of neighbouring cells is an edge with its own code (a vector that describes the pair's "
                "relative geometry and state); the edge computations are about 43 percent of a training update. "
                "The baseline edge code has 96 values; the arm halves it to 48, about 25 percent cheaper per update. "
                "Set A, 60 epochs cosine.",
            ],
            [
                d.a_table(
                    "Set A",
                    [("base", "edge code width 96 (baseline)"), ("edge48", ARM_NAMES["edge48"])],
                    ["edge_hidden_dim"],
                )
            ],
            [
                "Winner: a tie; 48 is the cheaper choice. "
                + beats("edge width 96", f["base"], "edge width 48", f["edge48"])
                + f". Rollouts: {f['edge48'].surv} against {f['base'].surv}, within the survival noise. Single seed.",
            ],
        )
    )

    # 5 heads ------------------------------------------------------------------------------------------------
    out.append(
        Section(
            "Attention heads",
            [
                "Attention splits each token into heads that each look at the neighbourhood separately and are "
                "joined again afterwards. The baseline has 6 heads of 32 values; the arm has 12 heads of 16 values "
                "at the same width (a finer split, 4 percent more cost). Set A, 60 epochs cosine.",
            ],
            [
                d.a_table(
                    "Set A",
                    [("base", "6 attention heads of 32 values (baseline)"), ("heads12", ARM_NAMES["heads12"])],
                    ["num_heads", "hidden_dim"],
                )
            ],
            [
                "Winner: a tie; keep 6 heads. "
                + beats("6 heads", f["base"], "12 heads", f["heads12"])
                + ". Single seed."
            ],
        )
    )

    # 6 translation ------------------------------------------------------------------------------------------
    out.append(
        Section(
            "Learned global translation: on/off, mode, which cells it reads",
            [
                "The per-cell corrections are capped at a fraction of a cell per query, so a free body (one that is "
                "not pinned) that falls or rests needs a separate move of the whole body each query. The translation "
                "module is the part of the network that predicts this move from the cells' tokens. Off: the body "
                "moves by one Newton step on its centre of mass computed from the contact forces (the 'implicit "
                "contact' step), with no learned part. Mode 'absolute': the module outputs a bounded shift and the "
                "shift is the whole move. Mode 'scaled': the module outputs one factor that scales the Newton step "
                "(exact at rest, so a resting body cannot slide; the proposed fix for resting bodies that crept). "
                "Which cells: the v7 and v8 module read only the cells that hold a contact token; the all-cells "
                "version reads every cell of the body, since the move depends on the whole inertia and stiffness.",
            ],
            [
                d.a_table(
                    "Set A: on/off and mode (60 epochs cosine)",
                    [
                        ("base", "learned translation on, absolute mode, reads contact cells (baseline)"),
                        ("scaled", "learned translation on, scaled mode, reads contact cells"),
                        ("no_translation", ARM_NAMES["no_translation"]),
                    ],
                    ["learned_translation", "translation_mode", "translation_cells"],
                ),
                d.c_table(
                    "Set C: which cells the module reads (2-layer combination, cooled copies). " + C_SCHEDULE,
                    [
                        (COMBO_CONTACT, 20, "translation reads the contact cells only"),
                        (COMBO, 20, "translation reads all cells"),
                        (COMBO_CONTACT, 40, "translation reads the contact cells only"),
                        (COMBO, 40, "translation reads all cells"),
                    ],
                    ["translation_cells"],
                    overrides={
                        COMBO_CONTACT: "`translation_cells` contact (the run of tag 'combo'; the config file was "
                        "changed to 'all' for the restart)"
                    },
                ),
            ],
            [
                "Winner: the learned translation stays on, in the absolute mode; the cells it reads make no measured "
                "difference. On against off: "
                + beats("learned translation", f["base"], "no learned translation", f["no_translation"])
                + f". Without it only {f['no_translation'].surv} rollouts survive and the energy rises by "
                f"{-f['no_translation'].energy:.1f} times the start energy over 8 queries (the others remove about "
                f"{f['base'].energy * 100:.0f} percent). Absolute against scaled, per query: "
                + beats("scaled", f["scaled"], "absolute", f["base"])
                + f". But the scaled mode fails in rollouts: {f['scaled'].surv} survived on the VM and "
                f"{d.osmo['scaled'][0][0].surv} on the cluster, against {f['base'].surv} for absolute. Rollouts "
                "decide: absolute wins.",
                "Which cells (set C, cooled): "
                + beats("all cells", L(COMBO, 20), "contact cells", L(COMBO_CONTACT, 20))
                + " at epoch 20; "
                + beats("all cells", L(COMBO, 40), "contact cells", L(COMBO_CONTACT, 40))
                + " at epoch 40. All cells is the default by Anka's decision of 2026-10-13, not by this measurement. "
                "Single seed.",
            ],
        )
    )

    # 7 contact fusion ---------------------------------------------------------------------------------------
    out.append(
        Section(
            "How the contact vector joins the cell features",
            [
                "A cell in contact gets a 16-value contact vector pooled from its contact tokens (one token per "
                "contact pair). 'Concat' appends the vector to the cell's input features before the node encoder "
                "(the small network that turns the inputs into the token; v8). 'Add' projects the vector to the "
                "token width and adds it to the encoder's output. Set A, 60 epochs cosine.",
            ],
            [
                d.a_table(
                    "Set A",
                    [
                        ("base", "contact vector appended to the inputs, 'concat' (baseline)"),
                        ("contact_add", "contact vector added to the encoded cell code, 'add'"),
                    ],
                    ["contact_fusion"],
                )
            ],
            [
                "Winner: a tie. "
                + beats("add", f["contact_add"], "concat", f["base"])
                + f". Rollouts {f['contact_add'].surv} against {f['base'].surv} (survival noise). 'Add' is in the "
                "combination runs because it is simpler, not because it measured better. Single seed.",
            ],
        )
    )

    # 8 penalty weight ---------------------------------------------------------------------------------------
    out.append(
        Section(
            "Energy-increase penalty weight in the loss",
            [
                "The training loss per body is the elastic energy after the query (passed through asinh, a log-like "
                "function that tames large values) plus a penalty when the query raised the energy: w times "
                "asinh(relu(E_after - E_before) / scale). The weight w sets how strongly a step uphill is punished. "
                "Tested in set A (w 1 against 0, fusion gradient input) and again in set B (w 0, 0.3, 1, 3; local "
                "gradient input, all-cells translation). The two sets are not comparable with each other.",
            ],
            [
                d.a_table(
                    "Set A (60 epochs cosine)",
                    [("base", "penalty weight 1 (baseline)"), ("nopenalty", "penalty weight 0 (no penalty)")],
                    ["energy_increase_weight"],
                ),
                d.b_table(
                    "Set B (60 epochs cosine)",
                    [
                        ("pen0", "penalty weight 0 (no penalty)"),
                        ("pen03", "penalty weight 0.3"),
                        ("base", "penalty weight 1 (control)"),
                        ("pen3", "penalty weight 3"),
                    ],
                    ["energy_increase_weight"],
                ),
            ],
            [
                "Winner: weight 3 (set B). "
                + beats("weight 3", c["pen3"], "weight 1", c["base"])
                + "; "
                + beats("weight 1", c["base"], "weight 0", c["pen0"])
                + "; "
                + beats("weight 1", c["base"], "weight 0.3", c["pen03"])
                + ". In set A the same question gave: "
                + beats("weight 1", f["base"], "weight 0", f["nopenalty"])
                + "; so the two sets disagree on whether the penalty can be dropped, and set B, planned as the "
                "decisive run, says it is needed. Single seed; the planned seeds 75 and 76 were cancelled.",
            ],
        )
    )

    # 9 loss variants ----------------------------------------------------------------------------------------
    out.append(
        Section(
            "Loss form and scaling variants",
            [
                "The control loss per body is asinh(E_after / scale) + w asinh(relu(E_after - E_before) / scale) "
                "with scale = max(|E_before|, floor); the floor is the body's weight times one cell, so a body "
                "whose energy is already below the floor is not pushed further. The variants change one piece each. "
                "Linear penalty: the increase term without the asinh bound. Scale by the floor only: large-energy "
                "states weigh more. Change form: the target is the energy change, not the absolute energy after. "
                "Floor x 0.1 or x 10: nearly settled bodies weigh more or less. Cell weight: bodies weighted by their "
                "cell count in the batch mean instead of equally. Set B, 60 epochs cosine.",
            ],
            [
                d.b_table(
                    "Set B",
                    [
                        ("base", "control loss (energy form, scale by the energy before, floor x 1, equal bodies)"),
                        ("penlinear", "linear increase penalty (no asinh bound)"),
                        ("scalefloor", "scale by the floor only"),
                        ("change", "change form: target is the energy change"),
                        ("floor01", "loss floor x 0.1"),
                        ("floor10", "loss floor x 10"),
                        ("cellweight", "bodies weighted by cell count"),
                    ],
                    ["loss_form", "loss_scale", "loss_floor_scale", "loss_body_weight", "bounded_increase"],
                )
            ],
            [
                "Winner: the control loss; no variant beats it. "
                + "; ".join(
                    beats("control", c["base"], name, c[arm])
                    for arm, name in (
                        ("penlinear", "linear penalty"),
                        ("scalefloor", "scale by floor"),
                        ("change", "change form"),
                        ("floor01", "floor x 0.1"),
                        ("floor10", "floor x 10"),
                        ("cellweight", "cell weight"),
                    )
                )
                + ". Single seed.",
            ],
        )
    )

    # 10 static scenes ---------------------------------------------------------------------------------------
    out.append(
        Section(
            "Static scenes in training",
            [
                "A static scene is a training scene entirely at rest: no drift, no body velocity, no deformation, "
                "every free body resting and every pinned body held. With 10 percent of such scenes the network "
                "sees rest and can learn to keep it (resting bodies crept in v8). The control has none. Set C, "
                "2-layer combination, cooled copies.",
            ],
            [
                d.c_table(
                    "Set C. " + C_SCHEDULE,
                    [
                        (NOSTATIC, 20, "no static scenes (0 percent)"),
                        (COMBO, 20, "10 percent static scenes (combination baseline)"),
                        (NOSTATIC, 40, "no static scenes (0 percent)"),
                        (COMBO, 40, "10 percent static scenes (combination baseline)"),
                    ],
                    ["static_scene_fraction"],
                )
            ],
            [
                "Winner: a tie. "
                + beats("10 percent static", L(COMBO, 20), "none", L(NOSTATIC, 20))
                + " at epoch 20; "
                + beats("10 percent static", L(COMBO, 40), "none", L(NOSTATIC, 40))
                + " at epoch 40. The benchmark's states are not rest states, so a gain in keeping rest would not "
                "show here. Single seed.",
            ],
        )
    )

    # 11 correction form -------------------------------------------------------------------------------------
    keys_corr = ["correction_direction", "translation_mode"]
    out.append(
        Section(
            "Correction form: squash / unit direction / capless global norm / capless per-cell norm",
            [
                "For every cell the network outputs a 21-value correction (7 deformation modes times 3 directions) "
                "and a step length; the correction moves the cell's corners. 'Squash' (v1 to v8): the raw vector is "
                "bounded by raw / sqrt(1 + |raw|^2), which still carries a length of its own, times a per-cell step "
                "that a sigmoid caps at 0.05 cells, so two magnitudes multiply. 'Unit direction': the vector is "
                "normalised to length 1 per cell, so the step head alone sets the magnitude; the cap stays. "
                "'Capless global norm': the vector field is normalised to root-mean-square 1 over the body's cells "
                "and one positive norm per body scales it (the exp of a linear head, no upper bound). 'Capless "
                "per-cell norm': the unit direction with a positive per-cell length exp(step head), no cap. The two "
                "capless forms also switch the translation module to its capless 'lognorm' output (a direction and "
                "the log of the length), so they change two things at once. Set C, 2-layer combination, cooled.",
            ],
            [
                d.c_table(
                    "Set C, epoch 20. " + C_SCHEDULE,
                    [
                        (COMBO, 20, "squash with step cap (combination baseline)"),
                        (UNIT, 20, "unit direction per cell with step cap"),
                        (CELLNORM, 20, "capless per-cell norm"),
                        (GNORM, 20, "capless global norm per body (norm from the mean cell token)"),
                        (GNORM_T, 20, "capless global norm per body (norm from the translation module)"),
                    ],
                    keys_corr,
                ),
                d.c_table(
                    "Set C, epoch 40 (no per-cell norm point yet)",
                    [
                        (COMBO, 40, "squash with step cap (combination baseline)"),
                        (UNIT, 40, "unit direction per cell with step cap"),
                        (GNORM, 40, "capless global norm per body (norm from the mean cell token)"),
                        (GNORM_T, 40, "capless global norm per body (norm from the translation module)"),
                    ],
                    keys_corr,
                ),
            ],
            [
                "Winner: the capless global norm. Epoch 40: "
                + beats("capless global norm (pooled)", L(GNORM, 40), "squash", L(COMBO, 40))
                + "; "
                + beats("capless global norm (pooled)", L(GNORM, 40), "unit direction", L(UNIT, 40))
                + "; "
                + beats("unit direction", L(UNIT, 40), "squash", L(COMBO, 40))
                + f"; the translation-source variant reaches {fmt_err(L(GNORM_T, 40).S)}. Epoch 20: "
                + beats("capless per-cell norm", L(CELLNORM, 20), "unit direction", L(UNIT, 20))
                + "; "
                + beats("capless global norm (pooled)", L(GNORM, 20), "capless per-cell norm", L(CELLNORM, 20))
                + "; "
                + beats("unit direction", L(UNIT, 20), "squash", L(COMBO, 20))
                + ".",
                f"The capless arms change the translation output too (confound). Rollouts: the pooled global norm "
                f"survived {L(GNORM, 20).surv} and {L(GNORM, 40).surv}, squash {L(COMBO, 20).surv} and "
                f"{L(COMBO, 40).surv}. The residual in newtons agrees: {L(GNORM, 40).residual:.0f} N against "
                f"{L(COMBO, 40).residual:.0f} N at epoch 40. Single seed.",
            ],
        )
    )

    # 12 norm source -----------------------------------------------------------------------------------------
    out.append(
        Section(
            "Where the body norm is read from",
            [
                "In the capless global norm form, one number per body sets how far all its cells move. 'Pooled': the "
                "exp of a linear head on the mean of the body's cell tokens. 'Translation module': one more output "
                "column of the translation module, which pools the body's cells by attention, sees the body's "
                "motion (its kinematics) and the other bodies, and shares that representation with the translation. "
                "'Query slots': 4 learned query vectors attend over the body's cells and a head reads them (added "
                "2026-10-15; no benchmark point yet). Set C, 2-layer combination, cooled.",
            ],
            [
                d.c_table(
                    "Set C. " + C_SCHEDULE,
                    [
                        (GNORM, 20, "norm from the mean cell token (pooled)"),
                        (GNORM_T, 20, "norm from the translation module"),
                        (GNORM, 40, "norm from the mean cell token (pooled)"),
                        (GNORM_T, 40, "norm from the translation module"),
                    ],
                    ["global_norm_source"],
                )
            ],
            [
                "Winner: the translation module. "
                + beats("translation module", L(GNORM_T, 20), "pooled", L(GNORM, 20))
                + " at epoch 20; "
                + beats("translation module", L(GNORM_T, 40), "pooled", L(GNORM, 40))
                + f" at epoch 40. Rollouts: the translation source survived {L(GNORM_T, 20).surv} at epoch 20 "
                f"against {L(GNORM, 20).surv} for pooled, and {L(GNORM_T, 40).surv} against {L(GNORM, 40).surv} at "
                "epoch 40, so its lead in error left came with worse survival early on. The query-slots source has no result "
                "yet. Single seed.",
            ],
        )
    )

    # 13 contact pooling -------------------------------------------------------------------------------------
    out.append(
        Section(
            "Contact token pooling",
            [
                "A cell can have up to 24 contact tokens (one per contact pair). The contact encoder pools them into "
                "the cell's 16 contact channels. 'Mean and max': the mean and the maximum over the tokens (every run "
                "up to 2026-10-14). 'Query slots': k learned query vectors attend to the tokens and their k outputs "
                "are projected to the channels (the Set Transformer's pooling by attention), k = 4 or 8; about 24k "
                "or 41k more parameters, no measurable time. Set C, 2-layer combination, cooled, epoch 20 only.",
            ],
            [
                d.c_table(
                    "Set C, epoch 20. " + C_SCHEDULE,
                    [
                        (COMBO, 20, "mean and max pooling (combination baseline)"),
                        (SLOTS4, 20, "4 learned query slots"),
                        (SLOTS8, 20, "8 learned query slots"),
                    ],
                    ["contact_pooling", "contact_query_slots"],
                    overrides={COMBO: "`contact_pooling` meanmax"},
                )
            ],
            [
                "Winner: a tie; mean and max stays the default. "
                + beats("4 query slots", L(SLOTS4, 20), "mean and max", L(COMBO, 20))
                + "; "
                + beats("8 query slots", L(SLOTS8, 20), "mean and max", L(COMBO, 20))
                + ". The plan's follow-ups (a cell-dependent offset to the slots, a wider contact vector) were "
                "conditional on a win above the noise, which did not come. Single seed, one epoch point.",
            ],
        )
    )

    # 14 schedule --------------------------------------------------------------------------------------------
    gaps, capped, capless = [], [], []
    for (run, epoch), p in sorted(d.points.items()):
        if "raw" in p and "cooled" in p:
            gap = p["raw"].S - p["cooled"].S
            (capless if run in CAPLESS_RUNS else capped).append(gap)
            cells = [
                str(epoch),
                fmt_err(p["raw"].S),
                p["raw"].surv,
                fmt_err(p["cooled"].S),
                p["cooled"].surv,
                f"{10.0**gap:.2f}",
            ]
            gaps.append(Row(RUN_NAMES[run], run, "", cells))
    out.append(
        Section(
            "Learning-rate schedule: cosine 60 epochs vs constant + cooldown",
            [
                "The learning rate is the size of each weight update. Set A and set B used one cosine schedule: the "
                "rate falls from 1.4e-4 to 1e-6 over 60 epochs and the run ends. Set C never stops: the rate stays "
                "at 1.4e-4, and every 20 epochs a copy of the network is 'cooled' (5 more epochs while the rate "
                "falls to 1e-6) so that a steady network can be scored while the main run goes on. No run was "
                "trained both ways, so the two schedules were never compared on the same network; the table shows "
                "what the cooldown does.",
            ],
            [
                Table(
                    "Set C: raw network at the constant rate against its cooled copy, same epoch. Raw error divided by "
                    f"cooled error: {10 ** min(capped + capless):.2f} to {10 ** max(capped + capless):.2f} (above 1: the cooled copy "
                    "is better).",
                    [
                        "Epoch",
                        "Error left, raw (%)",
                        "Survived, raw",
                        "Error left, cooled (%)",
                        "Survived, cooled",
                        "Raw error / cooled error",
                    ],
                    gaps,
                )
            ],
            [
                "No verdict on cosine against constant + cooldown: no same-network comparison exists (set A ran "
                "cosine, set C constant, with other changes between them). What is measured: for the capped forms "
                f"(squash, unit direction) a raw constant-rate checkpoint carries {10 ** min(capped):.1f} to "
                f"{10 ** max(capped):.1f} times the error of its cooled copy; for the capless forms the factor is "
                f"{10 ** min(capless):.2f} to {10 ** max(capless):.2f} (the raw network is sometimes the better one). Read "
                "only cooled networks.",
            ],
        )
    )

    # 15 training length -------------------------------------------------------------------------------------
    length_rows = []
    for run in (COMBO, COMBO_CONTACT, L3, NOSTATIC, UNIT, GNORM, GNORM_T):
        epochs = sorted(e for (r, e) in d.points if r == run and "cooled" in d.points[(r, e)])
        cells = [fmt_err(L(run, e).S) if e in epochs else "-" for e in (20, 40, 60)]
        steps = []
        for a, b in itertools.pairwise(epochs):
            change = L(run, b).S - L(run, a).S
            steps.append(f"{fmt_change(change)} ({grade(change)})")
        cells.append("; ".join(steps) or "-")
        length_rows.append(Row(RUN_NAMES[run], run, "", cells))
    final_rows, exceptions = [], []
    for arm in sorted(d.finals, key=lambda a: d.finals[a].S):
        fin, best = d.finals[arm], d.bests[arm]
        if fin.S >= best.S:
            exceptions.append(f"`{arm}` ({grade(fin.S - best.S)})")
        cells = [
            fmt_err(fin.S),
            fin.surv,
            str(best.epoch),
            fmt_err(best.S),
            f"{'final' if fin.S < best.S else 'best-validation'} by {rel(fin.S - best.S):.1f} % ({grade(fin.S - best.S)})",
        ]
        final_rows.append(Row(ARM_NAMES[arm], f"{arm}_s{SEED}-60ep", "", cells))
    better_final = len(final_rows) - len(exceptions)
    wave_rows = []
    for arm in sorted(d.wave2, key=lambda a: ARM_NAMES.get(a, a)):
        w1 = d.wave1.get("no_head" if arm == "no_translation" else arm)
        if w1 is not None:
            cells = [f"{w1[1]} ({w1[0]} GPUs)", f"{d.wave2[arm][1]} ({d.wave2[arm][0]} GPUs)"]
            wave_rows.append(Row(ARM_NAMES[arm], f"{arm}_s{SEED}", "", cells))
    out.append(
        Section(
            "Training length (epochs)",
            [
                "How much training a network gets. Set C gives a direct reading: the same run is scored (cooled) at "
                "epochs 20, 40 and, for the 3-layer run, 60. Set A gives two indirect readings: the epoch-60 "
                "network against the checkpoint that the in-training validation picked as best (taken at epochs 2 "
                "to 59), and the first wave of 20-epoch runs against the 60-epoch runs on the validation metric "
                "(the mean force residual in newtons after a 128-step rollout on 4 held-out scenes; not the "
                "benchmark, and about 30 percent resolution).",
            ],
            [
                Table(
                    "Set C: error left (%) of the cooled copies by epoch (lower is better); the last column is the change "
                    "of the error left per 20 epochs, in percent of the value, with its grade (negative: less error). "
                    + C_SCHEDULE,
                    [
                        "Error left at epoch 20 (%)",
                        "Error left at epoch 40 (%)",
                        "Error left at epoch 60 (%)",
                        "Change per 20 epochs",
                    ],
                    length_rows,
                ),
                Table(
                    "Set A: the epoch-60 network against the best-validation checkpoint of the same run "
                    f"(the final is better in {better_final} of {len(final_rows)} arms).",
                    [
                        "Error left, final (epoch 60) (%)",
                        "Survived, final",
                        "Best-validation epoch",
                        "Error left, best-validation (%)",
                        "Final minus best",
                    ],
                    final_rows,
                ),
                Table(
                    "Set A arms, validation metric only (median of the last five epochs, in N; from the results "
                    "document): 20 epochs (wave 1, mixed GPU counts) against 60 epochs (wave 2). A dash: fewer than "
                    "half the rollouts survived.",
                    ["20 epochs, validation metric (N)", "60 epochs, validation metric (N)"],
                    wave_rows,
                ),
            ],
            [
                "Winner: more epochs, for every arm measured. Set C: every run improves from epoch 20 to 40 (the "
                "changes and grades are in the table); the 3-layer run improves again from 40 to 60, by less. Set "
                f"A: the epoch-60 network beats the best-validation checkpoint in {better_final} of "
                f"{len(final_rows)} arms (the exceptions: {', '.join(exceptions)}), so the final checkpoint is the "
                "one to score. The 60-epoch runs end 20 to 40 percent below their 20-epoch twins on the validation "
                "metric. No run has reached a plateau on the benchmark yet. Single seed.",
            ],
        )
    )
    return out


def closing(d: Data) -> list[Section]:
    not_measured = Section(
        "Decided without an ablation",
        [
            "These choices are in the current defaults but were not measured against their alternative; they are "
            "not wins of this page. Choices adopted after a measured tie (contact vector 'add', 10 percent static "
            "scenes) are in their sections above.",
        ],
        [],
        [
            "Gradient input 'local' (the network's physical input gradient projected on the local modes, without "
            "the fusion solve) instead of 'fusion': chosen for cost. A 20-epoch pair at 128k cells was trained "
            "(`generated/benchmark_20261012/gradpair/`), but its benchmark run crashed on unknown config keys and "
            "holds no scores, so there is no result.",
            "The translation module reading all cells: made the default by Anka's decision of 2026-10-13 (the move "
            "depends on the whole body); the set C comparison above is a tie.",
            "The capless forms (`correction_direction` cell_norm and `translation_mode` lognorm) as defaults since "
            "2026-10-14 22:40 UTC: the capless global norm measured well (set C), but the per-cell norm that is the "
            "default has one epoch-20 point and equals the capped unit direction there.",
        ],
    )
    gaps = Section(
        "Results that do not exist yet",
        [],
        [],
        [
            "The capless global norm with the query-slots source (`L2combo_globalnorm_query_slots`): still training "
            "(epoch 15 of its first 20 on 2026-10-15), no benchmark point.",
            "The capless per-cell norm (`L2combo_cell_norm`): epoch 20 only.",
            "The 20-epoch arms of the first wave were never scored by the benchmark; only their validation metric "
            "exists.",
            "LeCO's output form (`L2combo_lecoscale`) was stopped at epoch 10 and deleted; no score.",
            "No second seed for any arm.",
        ],
    )
    rel_sources = {k: str(v.relative_to(ROOT)) for k, v in SOURCES.items()}
    sources = Section(
        "Sources",
        [
            "Files read by `experiments/lido/ablation_summary.py` (paths relative to the worktree). Arm definitions: "
            "`experiments/lido/configs/ablation_60ep/` (set A), `ablation_loss/` (set B), `ablation_combo/` (set "
            f"C), each arm compared with its set's base config. Option descriptions and cost factors: `{rel_sources['plan']}`. "
            f"Validation metrics: `{rel_sources['results']}`.",
        ],
        [
            Table(
                "Benchmark files and their minimum detectable difference (percent of the value)",
                ["Minimum detectable difference"],
                [
                    Row(
                        "Set A, all 16 finals and best-validation checkpoints (VM)",
                        rel_sources["A_local"],
                        "",
                        [fmt_diff(d.mdd_local)],
                    ),
                    Row(
                        "Set A, 8 finals rescored on the OSMO cluster (finals job)",
                        rel_sources["A_osmo_finals"],
                        "",
                        [fmt_diff(d.mdd_osmo_finals)],
                    ),
                    Row(
                        "Set A, 4 finals rescored on the OSMO cluster (test job)",
                        rel_sources["A_osmo_test"],
                        "",
                        [fmt_diff(d.mdd_osmo_test)],
                    ),
                    Row(
                        "Set A, best-validation checkpoints on the OSMO cluster",
                        rel_sources["A_osmo_bests"],
                        "",
                        [fmt_diff(d.mdd_osmo_bests)],
                    ),
                    Row("Set B, the 10 loss arms", rel_sources["B_loss"], "", [fmt_diff(d.mdd_loss)]),
                    Row(
                        "Set C, the combination runs every 20 epochs (raw and cooled)",
                        rel_sources["C_points"],
                        "",
                        ["-"],
                    ),
                ],
                first_headers=["Set", "File"],
            )
        ],
        [],
    )
    return [not_measured, gaps, sources]


# ----------------------------------------------------------------------------------------------------------------
# Rendering


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def html_inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    return re.sub(r"(https?://[^\s)]+)", r'<a href="\1">\1</a>', s)


def table_headers(t: Table) -> list[str]:
    has_config = any(r.config for r in t.rows)
    return list(t.first_headers) + (["Config"] if has_config else []) + t.headers


def table_cells(t: Table, r: Row) -> list[str]:
    has_config = any(x.config for x in t.rows)
    return [r.name, r.run] + ([r.config] if has_config else []) + r.cells


def to_markdown(sections: list[Section], title: str) -> str:
    out = [f"# {title}", ""]
    for s in sections:
        out += [f"## {s.title}", ""]
        for p in s.explanation:
            out += [p, ""]
        for t in s.tables:
            out += [f"**{t.caption}**", ""]
            headers = table_headers(t)
            out.append("| " + " | ".join(headers) + " |")
            out.append("|" + "---|" * len(headers))
            for r in t.rows:
                cells = table_cells(t, r)
                if r.best:
                    cells[0] = f"**{cells[0]}**"
                out.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
            out.append("")
        for i, v in enumerate(s.verdict):
            if s.tables:
                out += [("Verdict: " if i == 0 else "Note: ") + v, ""]
            else:
                out += [f"- {v}", ""]
    return "\n".join(out)


STYLE = """
body{font-family:system-ui,sans-serif;margin:24px auto;max-width:1240px;padding:0 16px;line-height:1.45;color:#1a1a1a;background:#fff}
h1{font-size:26px;margin-bottom:4px}h2{font-size:20px;margin-top:36px;border-bottom:1px solid #ddd;padding-bottom:4px}
p{max-width:900px}table{border-collapse:collapse;font-size:13px;margin:8px 0 16px}
th,td{border:1px solid #ccc;padding:4px 8px;text-align:left;vertical-align:top}th{background:#f0f0f0}
tr.best td:first-child{font-weight:700}caption{text-align:left;font-weight:600;padding:4px 0;caption-side:top}
code{background:#f4f4f4;padding:1px 3px;font-size:12px}
.verdict{border-left:4px solid #2a6;padding:6px 12px;margin:8px 0;background:#f6fbf8;max-width:900px}
.note{border-left:4px solid #bbb;padding:6px 12px;margin:8px 0;background:#f7f7f7;max-width:900px}
.verdict b{color:#176}nav ul{columns:2;max-width:900px}.muted{color:#555}td:nth-child(2){font-family:monospace;font-size:12px}
@media (prefers-color-scheme:dark){body{background:#111;color:#e6e6e6}th{background:#222}th,td{border-color:#444}
code{background:#222}.verdict{background:#13201a;border-color:#3b8}.note{background:#1c1c1c;border-color:#555}
h2{border-color:#333}.muted{color:#aaa}}
"""


def to_html(sections: list[Section], title: str) -> str:
    out = [
        f"<h1>{html_inline(title)}</h1>",
        f"<p class='muted'>Built {DATE} by <code>experiments/lido/ablation_summary.py</code>.</p>",
        "<nav><ul>"
        + "".join(f"<li><a href='#{slug(s.title)}'>{html_inline(s.title)}</a></li>" for s in sections)
        + "</ul></nav>",
    ]
    for s in sections:
        out.append(f"<h2 id='{slug(s.title)}'>{html_inline(s.title)}</h2>")
        for p in s.explanation:
            out.append(f"<p>{html_inline(p)}</p>")
        for t in s.tables:
            rows = []
            for r in t.rows:
                cls = " class='best'" if r.best else ""
                rows.append(f"<tr{cls}>" + "".join(f"<td>{html_inline(c)}</td>" for c in table_cells(t, r)) + "</tr>")
            out.append(
                f"<table><caption>{html_inline(t.caption)}</caption><tr>"
                + "".join(f"<th>{html_inline(h)}</th>" for h in table_headers(t))
                + "</tr>"
                + "".join(rows)
                + "</table>"
            )
        if s.tables:
            for i, v in enumerate(s.verdict):
                cls, label = ("verdict", "Verdict.") if i == 0 else ("note", "Note.")
                out.append(f"<div class='{cls}'><b>{label}</b> {html_inline(v)}</div>")
        elif s.verdict:
            out.append("<ul>" + "".join(f"<li>{html_inline(v)}</li>" for v in s.verdict) + "</ul>")
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{html.escape(title)}</title><style>{STYLE}</style></head><body>{''.join(out)}</body></html>"
    )


def build() -> tuple[str, str]:
    d = Data()
    title = f"LIDO ablation summary, {DATE}: every option tested, grouped, with a verdict"
    all_sections = legend(d) + sections(d) + closing(d)
    return to_html(all_sections, title), to_markdown(all_sections, title)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "generated/ablation_summary_20261015"), help="directory for index.html")
    ap.add_argument(
        "--publish-slug", default=None, help="publish the directory as this artifact (render_scenes.publish)"
    )
    ap.add_argument("--quiet", action="store_true", help="do not print the Markdown version")
    args = ap.parse_args(argv)
    page, md = build()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page)
    if not args.quiet:
        print(md)
    print(f"wrote {out / 'index.html'} ({datetime.datetime.now(datetime.UTC):%Y-%m-%d %H:%M} UTC)")
    if args.publish_slug:
        from experiments.lido.render_scenes import publish

        url = publish(out, args.publish_slug)
        print(f"url: {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
