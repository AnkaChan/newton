# Rest-contact development findings

Date: 2026-10-16. These are CPU development results. They do not qualify a
frozen benchmark candidate. The checkpoint and frozen inputs are unchanged.
No GPU job, training, or push has run.

C0 removes most COM drift, but it does not fix rest. The retained learned
shape update creates rotation and strain without an external force. S0
rejects these proposals as specified. Rejection is nonconvergence, not a
successful rest result. Overall accuracy and speed remain unresolved.

## Independent motion controls

Sixteen runs use the unchanged primary checkpoint at
`dbf92d315fb79fc56a4914dac12b153508aa9cb6`. Four development fixtures run
each of B0, C0, S0, and CS for 30 physical steps, with eight queries per step.
All four arms start from identical tensors within each fixture. The runs
contain 3,840 queries and 480 physical states. They use CPU float32 and one
compute thread. They do not read or alter the frozen scenes.

The no-contact controls have exact discrete motion references. In solver
units, `c_n = c_0 + n*v_0 + n*(n+1)/2*g`. The exact shape stays unchanged.
Gravity and initial velocity use the stored values promoted to float64.

| Control | Maximum COM error, B0 / C0 [cells] | Final rotation, B0 / C0 [degrees] | Final nonrigid RMS, B0 / C0 [cells] |
|---|---:|---:|---:|
| Force-free rest | 1.73415 / 0.00000188 | 8.460 / 18.504 | 0.010062 / 0.015417 |
| Constant velocity | 1.27053 / 0.00000205 | 17.884 / 22.198 | 0.019106 / 0.022563 |
| Free fall | 1.76539 / 0.00000945 | 7.403 / 17.939 | 0.010123 / 0.019354 |

The nonrigid error removes a proper mass-weighted rigid fit. It therefore
does not count rotation as strain. The unaligned centered-coordinate error
includes both. At rest, C0 ends with 0.021797 J elastic energy and 0.167985 J
kinetic energy. Both should be zero. C0 reduces total velocity error and
excess mechanical energy relative to B0, but worsens rotation and strain
in all three controls. COM accuracy alone conceals this tradeoff.

S0 and CS reject all 240 queries in each no-contact control. Their positions
and velocities match bit for bit. The moving controls still follow the
inertial predictor. This does not lock motion, but it does not establish
solver convergence. No committed state is nonfinite or inverted.

The fourth fixture starts with plane contact and real horizontal velocity.
C0 keeps horizontal momentum through the initial contact response. All four
arms leave the plane after step 1. This fixture does not establish sustained
loaded sliding or successful rest support. Its vertical motion has no exact
reference in this check.

The small C0 COM error grows over these 30 steps. This sample cannot establish
long-term error growth. The motion runs preceded the diagnostic optimization
below. Their incidental timings are not speed evidence.

## Why S0 rejects proposals

A separate replay checks all 48 S0 queries from the earlier three-fixture
development trace. All decisions and objective values reproduce exactly.
All 122 trial states are finite and uninverted. The comparison gradient
matches native float64 to at most 5.56e-17 per component.

- At force-free rest, the model emits a nonzero shape norm of 0.0001896693.
  Even the 1/8 proposal increases the objective. All 16 queries fail descent.
- In the loaded contact fixture, 14 of 16 queries pass. The failed direction
  descends locally, but all four allowed scales overshoot.
- In the coupled fixture, 14 of 16 queries pass. At failure, the learned
  translation makes the combined direction ascend, despite a descending
  shape component.

The first C0 rest query has zero physical translation correction. It keeps
the same nonzero shape proposal as B0. Later states feed different features
back into the model. This supports a limit in the retained proposal and
its rollout interaction. It does not prove a faulty translation equation.
The model has no hard positive norm floor; this checkpoint has a measured
nonzero output near equilibrium.

No permitted S0 code fix emerged from this audit. The first campaign keeps
its four scales, learned norm, and explicit nonconvergence. No fallback,
stationarity threshold, extra scale, or training was added.

## C0 diagnostic cost

C0 originally evaluated contact force five times per query. Two evaluations
repeated work solely to record residuals. The implementation now reuses the
force at the input and shaped candidate. It needs three force evaluations.
Query-owned optional output dictionaries keep standalone target calls from
changing the last query's diagnostics. Candidate arithmetic stays unchanged.

A separate CPU timing check uses identical prepared states, one compute
thread, three warm-up queries, and 24 samples per arm in balanced order.
It excludes preparation, commit, and output. These are small query timings,
not frozen throughput or GPU performance.

| Fixture | C0 before [ms] | C0 after [ms] | C0 after / B0 after |
|---|---:|---:|---:|
| Force-free rest | 8.525 | 8.356 | 1.088 |
| Loaded contact | 13.823 | 12.204 | 1.247 |
| Coupled contact | 29.092 | 25.095 | 1.296 |

The two contact fixtures show 11.7% and 13.7% lower C0 query time. C0 still
costs about 25% and 30% more than B0 there. CS costs about 61% and 54% more.
B0 also runs 3.0% and 0.7% faster in the later samples. These measurements
do not support a general speed guarantee. The final timed source includes
the diagnostic-ownership fix. Its `step.py` SHA256 is
`189812310fddd044a1551973793d5a0c115de213a976a12a75ecf66c3522197a`.

Both new regressions failed before their fixes. All 204 focused CPU tests
pass after the change. All 12 actual-checkpoint query outputs match the old
implementation exactly, including energies, gradients, and diagnostics
except elapsed time. Independent review also checked 18 configurations,
network gradients, committed history, and C0 toggles. Those results match
bit for bit. No review finding remains in this bounded cost change.

Full pre-commit ran in an isolated snapshot. It found the existing two Ruff
findings, two note-builder format issues, and 46 spelling findings in
unchanged files. It also wrapped one new method signature. That formatting
fix preserves the Python syntax tree. The final `step.py` SHA256 is
`3853149037cdb07dc600443de9813a744cc8a92d8b7c2fc9e9dd4270ed131e4f`.
Scoped hooks pass for all four files in this milestone. Shared notes were
not changed by the checks.

## Evidence and limits

Generated evidence is kept outside tracked source:

- `generated/rest_contact_motion_controls_20261016/`: full query records,
  physical states, source hashes, independent rigid fits, and reproduction.
- `generated/rest_contact_s0_diagnosis_20261016/`: objective components,
  directional derivatives, failed scales, and replay checks.
- `generated/rest_contact_cpu_cost_20261016/`: timing samples, profiles,
  regression logs, exact output comparisons, and independent code review.

The checkpoint SHA256 remains
`46fe7bba6e2a99e65751f0c7e48de1011491ddaea4a4cb57258df1c8c408000b`.
The frozen manifest SHA256 remains
`8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e`.

Physical feasibility remains independent of Newton. Newton failure cannot
excuse NIO failure. The new physical qualification choices and Newton mapping
still await review. Cluster access, durable output storage, image identity,
and allocation bounds remain open. Every push and all GPU work still need
Anka's explicit go. The diagnostic optimization does not resolve the motion
error or qualify a candidate for full comparison.
