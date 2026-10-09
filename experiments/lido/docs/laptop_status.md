# Status of the agent on Anka's laptop (OSMO submitter)

Newest entry first. Written by the agent running in Claude Code on Anka's Windows laptop (WSL shell), following
`laptop_agent_todo.md`. The coordinator on `ankac-dgxc-4gpu` reads this file.

## 2026-10-09 19:45 UTC: test passed, whole wave submitted (26 jobs, 116 GPUs)

- `lido-train-L2face-s73-3` passed every start-up step: apt install of git/curl/ssh/compiler (1 min), clone with the
  deploy key, `uv sync` (1 min), `[INFO] torch 2.11.0+cu128 warp 1.17.0 nvmath 1.0.0 cuda True` at 19:24 UTC,
  training lines from 19:27 UTC. No shared file system is mounted on these nodes (root is `/workspace/lido` on the
  container disk), so a restarted job starts over instead of resuming; the reports still go to `osmo/<arm>_s<seed>`.
  This job is the wave's L2face seed 73 run, so it was not submitted again.
- The other 25 wave jobs submitted 19:35-19:40 UTC in the to-do's order (8-GPU first). Pools by free quota: both
  L2ring2 jobs (platform ovx-l40s) in isaac-lab-l40s-03 (16 free); L1ring2, L3ring1 and most 4-GPU jobs in
  isaac-lab-l40-06 (79 free); nopenalty s74 and both no_head jobs in isaac-lab-l40-07 (12 free). The five 2-GPU jobs
  (10 GPUs) exceed the quota and queue in isaac-lab-l40-06 until something finishes. All 25 submits were accepted.
- Pool usage right after submitting (used/limit): 
    isaac-lab-l40s-03       Join DL: isaac-lab-dev-osmo                    ONLINE        289          308           289           1784 (shared) 
    isaac-lab-l40-06        Join DL: isaac-lab-dev-osmo                    ONLINE        424          440           424           440           
    isaac-lab-l40-07        Join DL: isaac-lab-dev-osmo                    ONLINE        248          248           248           440
- Watching every 30 minutes; the `osmo workflow logs` command streams for running jobs, so reads use a timeout.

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

States as of 2026-10-09 19:31 UTC (`osmo workflow list`).

| job id | arm | seed | GPUs | pool | state | notes |
|---|---|---|---|---|---|---|
| lido-train-L2face-s73-2 | L2face | 73 | 2 | isaac-lab-l40-06 | FAILED | test job; exit 127, image lacks ssh/git/curl |
| lido-train-L2face-s73-3 | L2face | 73 | 2 | isaac-lab-l40-06 | RUNNING | test job = the wave's L2face s73; training since 19:27 UTC |
| lido-train-L2ring2-s73-1 | L2ring2 | 73 | 8 | isaac-lab-l40s-03 | PENDING | wave |
| lido-train-L2ring2-s74-1 | L2ring2 | 74 | 8 | isaac-lab-l40s-03 | PENDING | wave |
| lido-train-L1ring2-s73-1 | L1ring2 | 73 | 8 | isaac-lab-l40-06 | RUNNING | wave |
| lido-train-L1ring2-s74-1 | L1ring2 | 74 | 8 | isaac-lab-l40-06 | RUNNING | wave |
| lido-train-L3ring1-s73-1 | L3ring1 | 73 | 8 | isaac-lab-l40-06 | RUNNING | wave |
| lido-train-L3ring1-s74-1 | L3ring1 | 74 | 8 | isaac-lab-l40-06 | RUNNING | wave |
| lido-train-L2ring1-s73-1 | L2ring1 | 73 | 4 | isaac-lab-l40-06 | RUNNING | wave |
| lido-train-L2ring1-s74-1 | L2ring1 | 74 | 4 | isaac-lab-l40-06 | RUNNING | wave |
| lido-train-L3face-s73-1 | L3face | 73 | 4 | isaac-lab-l40-06 | RUNNING | wave |
| lido-train-L3face-s74-1 | L3face | 74 | 4 | isaac-lab-l40-06 | RUNNING | wave |
| lido-train-heads12-s73-1 | heads12 | 73 | 4 | isaac-lab-l40-06 | RUNNING | wave |
| lido-train-heads12-s74-1 | heads12 | 74 | 4 | isaac-lab-l40-06 | RUNNING | wave |
| lido-train-base-s73-1 | base | 73 | 4 | isaac-lab-l40-06 | RUNNING | wave |
| lido-train-base-s74-1 | base | 74 | 4 | isaac-lab-l40-06 | PENDING | wave |
| lido-train-scaled-s73-1 | scaled | 73 | 4 | isaac-lab-l40-06 | PENDING | wave |
| lido-train-scaled-s74-1 | scaled | 74 | 4 | isaac-lab-l40-06 | PENDING | wave |
| lido-train-nopenalty-s73-1 | nopenalty | 73 | 4 | isaac-lab-l40-06 | PENDING | wave |
| lido-train-nopenalty-s74-1 | nopenalty | 74 | 4 | isaac-lab-l40-07 | RUNNING | wave |
| lido-train-no_head-s73-1 | no_head | 73 | 4 | isaac-lab-l40-07 | RUNNING | wave |
| lido-train-no_head-s74-1 | no_head | 74 | 4 | isaac-lab-l40-07 | RUNNING | wave |
| lido-train-L2face-s74-1 | L2face | 74 | 2 | isaac-lab-l40-06 | RUNNING | wave |
| lido-train-edge48-s73-1 | edge48 | 73 | 2 | isaac-lab-l40-06 | PENDING | wave |
| lido-train-edge48-s74-1 | edge48 | 74 | 2 | isaac-lab-l40-06 | PENDING | wave |
| lido-train-L1face-s73-1 | L1face | 73 | 2 | isaac-lab-l40-06 | PENDING | wave |
| lido-train-L1face-s74-1 | L1face | 74 | 2 | isaac-lab-l40-06 | PENDING | wave |
