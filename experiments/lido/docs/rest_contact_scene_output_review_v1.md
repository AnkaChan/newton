# Committed observation output review

Date: 2026-10-16. Base commit: `a4d1e8bbe`.
Scope: the added return record in `bench/rest_contact_scene.py`.
Examined SHA256:
`22cfd8dbf3ba46d819fd0ed4a7ced09d9fe2a4c8c85bb60f1c2c16d5b3db31ee`.

Fit: **Fits**. The runner needs the committed COM and support evidence.
The return record exposes the measurements already used by the scorer.
It adds no threshold, sample, contact query, or physical-state change.

No demonstrated defect was found. The record is built after the existing
`add_step` call. Its world and support-relative COM coordinates match that
commit. The code copies each coordinate array. An output consumer cannot
change the scorer's previous coordinates through the returned record.
Unavailable coordinates remain `None`.

The support decisions, reasons, native contact rows, fall decisions, and
invalid reasons come from the same committed observation. The native
observer already owns copies of its contact arrays. The output adds no
rest mask, smoothing, reset, support substitution, or new fall criterion.

Twelve focused CPU sampler and runner tests passed. An independent probe
also changed every returned COM coordinate and checked that the scorer's
stored coordinates stayed unchanged. It compared all native contact fields
with the committed observation. The probe used a small development body.
No frozen trajectory or GPU work was used.

The scorer identity must include these new file bytes before a frozen run.
This review does not change the approved scorer semantics or approve a run.
