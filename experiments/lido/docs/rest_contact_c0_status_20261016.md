# C0 development milestone

Date: 2026-10-16. Status: implemented and checked on CPU development fixtures.
No frozen result, GPU timing, or claim of a ghost-sliding fix is available.

`Step(..., physical_translation_correction=True)` keeps the same network,
translation head, learned shape, and learned norm. Fusion first keeps the
current COM. One existing coupled physical translation solve then uses the
shaped candidate. It keeps the existing one-cell base trust bound and its
inertial-motion increase. Fixed pairs and physical slip anchors stay intact.
Contact absent from that pair list remains a known limit.

The option defaults to off. `translation_options` exposes it as a runtime
option. Saved configuration and checkpoint bytes do not change. Each query
records the learned translation, physical correction, effective bound, and
translation residual before the query, after shape fusion, and after the
physical correction. These values are diagnostics, not new pass criteria.

All 13 focused CPU tests pass. They cover zero residual, repeated free fall,
loaded ground contact, coupled unequal masses, shape and norm preservation,
exact pins, real frictionless sliding, the trust bound, one network call,
fixed anchors, and default-off behavior. An independent comparison with the
pre-change `Step` matched candidate, energy, gradient, achieved modes, and
norm bit for bit on both tested shape fixtures. The new API tests failed
before implementation. Disabling C0 reproduces the zero-residual drift failure.

The wider run had 90 passes, ten skips, and one failure in 101 tests.
`TestPinnedPathUnchanged.test_bitwise_reference` reports the same
`nocontact_f64[0]` candidate difference, `0.019061223802656624`, with the
pre-C0 `Step` from `e233a80bf`. This is an existing stored-reference mismatch.
The root agent separately read the C0 implementation and focused tests.

Full pre-commit ran in an isolated snapshot. It reports the existing baseline
notes and spelling issues recorded at the scorer milestone. Scoped hooks for
this change pass. No shared notes were modified by these checks.

Physical feasibility, Newton reference convergence, and NIO performance are
separate claims. Newton failure cannot excuse NIO failure. The frozen scenes,
thresholds, protocol, and primary weights remain fixed.

Next: integrate the separate S0 proposal check, audit the run drivers, and
prepare the capped OSMO jobs. GPU work and any push still require Anka's go.
