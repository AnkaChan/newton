# Rest-on-contact benchmark freeze v1

Anka froze the current benchmark on 2026-10-16. Do not change its scenes,
inputs, physics, time protocol, measured cohort, or criteria to improve a
result. Only proven benchmark bugs permit a correction. Preserve this version,
record the exact correction, and notify Anka after the change and before
using corrected results.

This rule supersedes older selection, replacement, and threshold-review text
in [the original plan](rest_on_contact_benchmark_plan.md). That plan remains
unchanged. All 12 scene files remain unchanged.

The frozen bundle contains 54 files. It includes exact inputs, the original
plan, baseline source and preview evidence, and hashes of the realized CPU
initial states. The states matched on a fresh rebuild of all 12 scenes.

- [Published freeze and proposed fix plan](https://ankachen.com/artifacts/nio-rest-contact-benchmark-v1-freeze-20261016/index.html)
- [Audit archive](https://ankachen.com/artifacts/nio-rest-contact-benchmark-v1-freeze-20261016/rest-contact-v1.zip)
- [Local manifest](rest_on_contact_benchmark_v1_manifest.json)
- Local bundle: `generated/rest_contact_benchmark_v1_freeze_20261016/`.

Manifest SHA256:

```text
8746979374035f2d138a40680c00c8f8ffc599373c77dfb49fc6c7826773447e
```

Archive SHA256:

```text
b2dd2385c65ddacc2d7a7d8b8c37b425542addfe0218590689af9b70d7a4c4de
```

Compare the manifest hash with Anka's chat record. Then extract the archive
and run `sha256sum -c SHA256SUMS` in its `rest-contact-v1` directory.
`origin_files.json` maps copies back to their source paths. Check those inputs
before and after each run. Record solver and scorer identities separately.

The test definition is frozen. The scorer and Newton reference are not
complete. Support-relative COM travel and support-loss time remain unmeasured.
Exact support-patch IDs and numerical degeneracy tolerances still need a
visible, reviewed specification. Do not silently choose these while testing a
fix. The bundle's `README.md` records all limits and the correction procedure.

No benchmark definition was changed to create this freeze. No simulation,
solver change, training job, OSMO order, commit, or push was made for it.
