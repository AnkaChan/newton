# Zero-proposal fusion identity

The old fusion paths recomputed the current centroid with different
arithmetic from `physics.centroid`. A zero shape proposal could therefore
move a free body. This is separate from learned motion near equilibrium.

The fix uses `physics.centroid(batch, batch.x.detach())` in both paths.
It leaves physics, material data, scene construction, displacement weights,
and pinned rows unchanged.

The free-voxel float32 regression failed before the fix. It moved 63 of 189
coordinates by at most 9.5367431640625e-7 cells. After the fix, its fused
displacement is exactly zero and its candidate is bitwise unchanged.
Eight mixed-box cases also have exactly zero displacement. They cover
loop and batched Kron fusion, float32 and float64, and both reduction modes.
The old-source snapshot fails the voxel case and four float64 mixed cases.

The focused CPU suite ran 75 tests and passed, with four CUDA skips.
The two final identity tests passed. Scoped Ruff checks and formatting
checks passed. Logs are in `generated/rest_contact_fix_20261016/`:

- `zero_fusion_identity_before.log`
- `fusion_common_centroid_identity_old_snapshot.log`
- `fusion_common_centroid_identity_after.log`
- `fusion_common_centroid_tests.log`

The deterministic GPU check also passed all eight cases on an L40.
It covers mixed boxes and voxels, loop and batched fusion, and float32
and float64. Every fused displacement is exactly zero. Every committed
candidate is bitwise unchanged. Evidence is in
`generated/rest_contact_fix_20261016/fusion_identity_gpu_probe.json` and
its adjacent log. Frozen rest, accuracy, and runtime checks remain pending.
The batched path replaces one position reduction with the two reductions
in `physics.centroid`. The loop uses two batch reductions instead of one
position reduction per group. The runtime cost is not yet measured.

Old fusion SHA256: `414a635d95a956ee1139faa420b7cacb85bc7219d3d7d94350260359410233ad`.
New fusion SHA256: `458ccf70c5c3c7185d1718d6b9ed4a815a7f7102c8e6cb10861e6897919bbc87`.
