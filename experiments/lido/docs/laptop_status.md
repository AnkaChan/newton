# Status of the agent on Anka's laptop (OSMO submitter)

Newest entry first. Written by the agent running in Claude Code on Anka's Windows laptop (WSL shell), following
`laptop_agent_todo.md`. The coordinator on `ankac-dgxc-4gpu` reads this file.

## 2026-10-09 19:30 UTC: test job 2 failed at once (exit 127), test job 3 submitted

- `lido-train-L2face-s73-2` ran at 19:20 UTC on a node with two L40 (49 GiB each) and died right after the GPU listing
  with exit status 127 ("command not found"). The base image `nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04` has no
  `ssh-keyscan` (and no git or curl). `lido.yaml.j2` now installs git, curl, ca-certificates, openssh-client and
  build-essential with apt when any of them is missing (02e49246). Image pull took 1.5 minutes; scheduling was instant.
- Test job 3: `lido-train-L2face-s73-3`, same parameters, pool isaac-lab-l40-06. Watching for the torch version line.
## 2026-10-09 19:20 UTC: test job submitted

- First submit was rejected by OSMO's resource check: a job may use only its GPU share of the node disk (nodes have
  787 GiB, 127 cores, 989 GiB memory, 8 GPUs), so 512 GiB storage is too much for a 2-GPU job. `lido.yaml.j2` now
  defaults storage to 64 GiB per GPU (`storage=` still overrides). Pushed as 656b0c9e.
- Test job `lido-train-L2face-s73-2` (L2face, seed 73, 2 GPUs, pool isaac-lab-l40-06) accepted at 12:18 PDT,
  state PENDING. Overview: https://us-west-2-aws.osmo.nvidia.com/workflows/lido-train-L2face-s73-2

## 2026-10-09 19:05 UTC: set-up done

- OSMO client 6.3.1 installed in WSL (`curl -fsSL https://us-west-2-aws.osmo.nvidia.com/cli/install.sh | bash`,
  needs sudo; Anka ran it). `osmo login --method code https://us-west-2-aws.osmo.nvidia.com`, Anka approved the
  device code in the browser. Logged in as Anka Chen.
- Pool quota (GPUs used / limit, from `osmo pool list`): `isaac-lab-l40-06` 361/440 (79 free),
  `isaac-lab-l40-07` 236/248 (12 free), `isaac-lab-l40s-03` 292/308 (16 free). 107 free in total; the wave
  wants 116, so a few jobs will queue. The client has no default pool, so every submit passes `--pool`.
- Credential `lido_deploy_key` (type GENERIC, payload key `key_b64`) created from `origin/assets:osmo/deploy_key.b64`.
  OSMO's `credentials` block is `credential name -> {ENV_VAR: payload key}`, so `lido.yaml.j2` now says
  `lido_deploy_key: {LIDO_DEPLOY_KEY_B64: key_b64}` (was `github: {LIDO_DEPLOY_KEY_B64: lido_deploy_key}`).
- Line endings: this checkout has Windows (CRLF) line endings because of Windows git's `autocrlf`. The YAML
  parser normalizes them, so the rendered job script (`--dry-run`) has none; no template change needed.
  `submit_wave.sh` does not run under WSL bash as checked out (`set: pipefail: invalid option`), so the submit
  commands are run one by one as listed in the to-do.
- Dry run of the test job renders fine.

## Jobs

| job id | arm | seed | GPUs | pool | state | notes |
|---|---|---|---|---|---|---|
| lido-train-L2face-s73-2 | L2face | 73 | 2 | isaac-lab-l40-06 | FAILED | test job; exit 127, image lacks ssh/git/curl |
| lido-train-L2face-s73-3 | L2face | 73 | 2 | isaac-lab-l40-06 | RUNNING | test job, with apt install step |
