# Newton rest-contact reference: independent code review

Date: 2026-10-16. Reviewer: `scorer_core`, separate from the adapter author.
Scope: the uncommitted reference adapter, tests, and mapping proposal at
base commit `a71edb0a8257a34f5821d629a571ce01b812fcee`.

**Fit: Fits.** This is a bounded experiment under `experiments/lido`. It
reuses Newton's contact pipeline and native force laws. It adds no Newton
public API or solver change.

**Requirements: code audit passed for preparation.** No remaining defect was
found in the reviewed scope after the corrections below. This is not a
reference qualification or approval of the proposed contact mapping.

**Standards:** focused tests, Ruff checks, and formatting pass. The adapter
keeps all mapping fields explicit. Production construction rejects missing
mapping approval. CPU development fixtures use a separate explicit flag.

The review applied `REVIEW_GUIDELINES.rst`, `CODING_GUIDELINES.rst`, and
`.claude/skills/code-review-newton/SKILL.md`. It checked frozen specification
section 7 against the current Newton and installed Warp source.

Three reproduced certificate defects were corrected with regression tests:
an extra float64 unit above the travel convergence limit, acceptance of
nonprotocol physical windows, and a crash on unavailable metric values.
The contact record now distinguishes raw feature distance (`gap_m`) from
signed surface clearance (`surface_gap_m`). This prevents subtracting the
interaction radius twice during support classification.

A later integration check found that the adapter always added a ground
plane. Frozen O01-O03 have no plane. The adapter now accepts an explicit
`ground_height_m=None`. The new CPU regression checks zero ground shapes
and contacts while body contact remains active after a real step. This
correction preceded all frozen reference runs; it changed no frozen input.

Validation used:

```bash
CUDA_VISIBLE_DEVICES='' uv run --no-sync -m unittest \
  experiments.lido.tests.test_rest_contact_reference \
  experiments.lido.tests.test_rest_contact_metrics
```

All 50 tests passed: 17 reference tests and 33 scorer tests. Only CPU devices
ran. The scorer tests cover every committed 600 Hz reference sample, the
unchanged physical windows, and six versus seven missing support intervals.
Separate analytical probes checked 105 upward body-contact rows at
`0.502999961 N` against `0.503 N`, opposite normals and swapped contact
points, and explicit ground, vertex-triangle, and edge-edge buffer overflow.

Source inspection confirmed native elastic and approach-damping laws,
physical-step start anchors, fixed ground stiffness with matching material
sides, exposed triangles and edges, actual tet nodal masses, exact held pins,
and post-step inversion checks. The proposed edge mask matches Warp's actual
squared-length cutoff. Parallel edges retain the native parallel branch.

The [mapping proposal](rest_contact_reference_mapping_v1.md) remains
**unapproved**. Anka must review its contact laws, clearances, and native
support-feature mask. The adapter emits observations, not support decisions.
The [fall-event rule](rest_contact_fall_rule_v1.md) is a separately recorded
delegated decision. The root agent reviewed it outside this adapter audit.
No frozen trajectory was run or qualified. No GPU preparation, OSMO job, or
benchmark comparison ran. Complete frozen qualification and the repeat check
remain required before comparisons.

Reviewed SHA256 identities:

| File | SHA256 |
|---|---|
| `bench/rest_contact_reference.py` | `6cb3e8e623b833f78fccd9f271a527f676a38c687cda7f8f6b095d8937c29191` |
| `tests/test_rest_contact_reference.py` | `09493402e92395cca27c28d505cc7e2308310f7ec81d34e07fb5e3006efe519a` |
| `docs/rest_contact_reference_mapping_v1.md` | `533badd8e8d9e1c9b59e0a57ba2bb3b0781c6e829fa107fa8319f514fab8516f` |
| `bench/rest_contact_metrics.py` | `fcbd898b2a0aeb55dae0cabd73ad4ee240f4710bfed6a9d56063f96ad3044b93` |
| `tests/test_rest_contact_metrics.py` | `1fad23b7a907d9eead95cad3e2e5ee1e71d9316bfce3654494b04859981336f8` |

Native dependencies inspected; paths below are relative to the repository:

```text
888e41a515c637bb83a3e643e3bd217f54a6ae445d6889e64fb657da9270fd98  experiments/lido/convergence_vbd.py
2af7257b84282fb4b4affba3da8062b5bbc73a1884c69b912455739db1de97a6  newton/_src/solvers/vbd/particle_vbd_kernels.py
8477ba71d7b366f99b120d8a573d9ca2cc767759a91a0af20a0978294e61c4b6  newton/_src/solvers/vbd/rigid_vbd_kernels.py
8f9e09417a2a0379e235e639327674678ac29d70631ca4c47c2e204e6e5a676a  newton/_src/solvers/vbd/solver_vbd.py
c8ab2a367f423a845501d9ea3996902568cdd7a532975cb08f5c0a939687ce58  newton/_src/geometry/kernels.py
5a1daf939a0f0488b43f376d99296960c3c06cf23eb2740419a972c3f2cfc88f  newton/_src/sim/builder.py
68cc1540d406fcf443276d632a58b792d8ad6f3dce98cd647dbfc48eebf9876b  .venv/lib/python3.12/site-packages/warp/native/intersect.h
```
