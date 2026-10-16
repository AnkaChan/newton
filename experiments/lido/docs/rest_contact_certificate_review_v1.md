# Reference certificate and NIO recorder review

Review date: 2026-10-16. Reviewer: `reference_adapter` agent.
Branch: `ankac/learned-instrinic-solver`.
Base commit: `a4d1e8bbe4728f1b741b40ec7fd97c61c082191e`.
The reviewed files were work in progress, outside that commit.

## Scope and result

Fit: **Fits.** This code belongs in the private NIO experiment. It adds no
public Newton API or user-authored USD schema.

The review covered the reference certificate assembler and its use before a
NIO run. It covered source identity, frozen cohorts, saved evidence, repeats,
and the NIO recorder's deadline and invalid-state paths. It followed
`REVIEW_GUIDELINES.rst` and `CODING_GUIDELINES.rst`.

No demonstrated defect remains in this scope at the hashes below. Physical
feasibility, Newton convergence, and NIO results remain separate. A failed
Newton run cannot excuse a failed NIO result.

## Findings corrected during review

- A certificate could name an incomplete source set. It now requires the
  complete current source sets. It also checks the installed Warp version
  and native closest-point header.
- Per-window metrics could name bodies outside the frozen cohort. Each
  window now requires the exact body and support-interface keys.
- A saved refinement summary could disagree with the embedded result. Each
  summary must now match. Saved inputs must also match the embedded identity.
- A repeat could use the wrong solver setting, omit states, use another body
  cohort, or contain an invalid event. The validator now checks these fields.
  It recomputes the repeat decision from the measured metrics and reviewed
  noise fraction.
- Refinements could occur in the wrong order. The validator now requires
  50, 100, and 200 iterations at 300 Hz, then 200 iterations at 600 Hz.
- Saved mapping values and qualification choices could differ from their
  review records. They must now match. The approved patch hash and saved
  source hex-mass evidence are also required.
- A NIO query eight could cross the deadline before the recorder saved its
  committed state. The recorder now saves that state before stopping.
- Finite positions could hide a nonfinite velocity. The recorder now records
  that invalid state and prevents a pass.

The source-set, summary, repeat, cohort, and deadline defects were reproduced
with synthetic records or small CPU fixtures. The four final mapping, policy,
patch-hash, and mass-evidence tests failed before their fixes. All pass now.

## Verification

This command passed all 34 tests: 23 certificate tests and 11 NIO recorder
tests.

```bash
CUDA_VISIBLE_DEVICES='' uv run --no-sync -m unittest \
  experiments.lido.tests.test_rest_contact_certificate \
  experiments.lido.tests.test_rest_contact_run
```

Ruff check and format check passed for the four files below. The certificate
fixtures use temporary synthetic records. Their review records say
`synthetic-test-only`. They do not approve a real mapping or threshold.

| File | SHA256 |
| --- | --- |
| `experiments/lido/bench/rest_contact_certificate.py` | `991497f4323c2dd849c56ead20dff76ae29e11980eb3fced971a822e5baaeb2d` |
| `experiments/lido/bench/rest_contact_run.py` | `aa8e3c932ef07b3ff9787be11154b7eedabf0d3b8ce2fb292e2a12c85d282ff6` |
| `experiments/lido/tests/test_rest_contact_certificate.py` | `1bc4ea03c8229e4466916b60f9abcacda87b37214b05d27d8a6b84dd93e72128` |
| `experiments/lido/tests/test_rest_contact_run.py` | `b7fd74026048944a023721bf784266bdfb3de4923b46eca57b1ffe7dde427625` |

## Limits

No frozen reference or NIO rollout ran in this review. No GPU work, OSMO job,
training, or push occurred. The review does not establish frozen-scene
convergence, repeat noise, physical feasibility, runtime cost, or a rest pass.
The mapping and qualification choices still require Anka's approval.

The certificate checks saved trace hashes and summary consistency. It does
not independently recompute every metric from the raw traces. The reference
sampler and scorer have separate reviews. The job supervisor must enforce
the hard allocation stop; recorder checks alone cannot interrupt a blocked
native call.
