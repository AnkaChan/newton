# Running LIDO on OSMO

OSMO runs a job as a container described by a workflow file. `lido.yaml.j2` is ours (a Jinja template, as OSMO expects; the `.j2` suffix keeps the YAML checker off it), adapted from Octi Zhang's Isaac
Lab workflow on 2026-10-09. One job = one training run of one arm at one seed, or one benchmark job.

## One-time setup (Anka, from a machine with the osmo CLI and pool access)

1. Store the jobs' deploy key as the OSMO credential `lido_deploy_key`. The private key file lives on
   `ankac-dgxc-4gpu` at `~/.config/lido/osmo_deploy_key`; its public half is registered on the private repository
   with write access. The credential value is the base64 of the file: `base64 -w0 ~/.config/lido/osmo_deploy_key`.
   Command: `osmo credential set lido_deploy_key --type GENERIC --payload-file key_b64=<file with the base64 text>`. OSMO maps payload key `key_b64` into the environment variable `LIDO_DEPLOY_KEY_B64`, as the `credentials` block says.
2. Check the pool names and GPU platforms you can use (`osmo` pool listing): the L40 pools are platform
   `ovx-l40` or `ovx-l40s`; H100 pools are `dgx-h100`.

## Submitting

Since 2026-10-09 jobs use 8, 4 or 2 GPUs of one node by the arm's cost (Anka's first-fit rule; see `submit_wave.sh`), 8 CPU
cores and 32 GiB per GPU, and the configs
of `experiments/lido/configs/ablation_8gpu/` (the 24-hour regime plus `continue_failed_jobs` and 16 spare scenes, so a
failed scene never stalls the other seven processes). One wave is the 13 arms of one seed, 104 GPUs; run seed 73
first, seed 74 when GPUs are free again. `--set num_gpu=1 config_set=ablation_24h` gives the old single-GPU job.


    osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --set arm=L2face seed=73 platform=ovx-l40
    bash experiments/lido/osmo/submit_wave.sh ovx-l40 dgx-h100          # prints the 20 commands of the wave
    bash experiments/lido/osmo/submit_wave.sh ovx-l40 dgx-h100 --go     # runs them

Values you can override with `--set`: `arm`, `seed`, `num_gpu` (DDP within one node), `num_cpu`, `memory`,
`storage`, `platform`, `image`, `job` (`train` or `bench`), `args` (extra trainer or bench arguments),
`report_minutes`.

## What a job does

1. Writes the deploy key, clones the private repository on the shared file system (`/mnt/amlfs-*/home/<user>/lido`)
   when it is mounted, else on the container disk.
2. `uv sync --locked --extra dev --extra torch-cu12` plus `nvmath-python[cu12]`: the environment of the DGXC VMs.
3. Trains with `experiments/lido/configs/ablation_24h/<arm>_s<seed>.json` into `<root>/runs/<arm>_s<seed>/`,
   resuming from `checkpoints/latest.pt` when the job was restarted.
4. Every 15 minutes, and at the end, pushes the run's small report files (and at the end `latest.pt` and
   `best_validation.pt`) to the repository branch `osmo/<arm>_s<seed>` under `experiments/lido/docs/osmo_runs/`.
   The coordinator fetches these branches and shows the runs on the campaign page.

## Open points to verify at the first submission

- The image: any image with CUDA 12.8 drivers' user space, git, curl and a C compiler works, since the Python
  environment comes from the lock file. `nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04` is the default; an
  internal image may be required by the pool.
- The credential mapping syntax (`credentials: lido_deploy_key: LIDO_DEPLOY_KEY_B64: key_b64`, verified 2026-10-09 against the OSMO docs: credential name, then environment variable to payload key) replaces Octi's
  example; adjust if OSMO names the block differently.
- The shared file system path pattern `/mnt/amlfs-*/home/<user>` comes from Octi's script; `cache_user` defaults to
  `ankac`.
