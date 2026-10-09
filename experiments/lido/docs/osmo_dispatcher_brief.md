# Brief for the OSMO dispatcher agent

You run on a machine inside the NVIDIA network that has the `osmo` client and is logged in (on 2026-10-09 Anka's
on-premises instance `ankac-eogl0x`; before that her laptop). OSMO is NVIDIA's batch system. Nobody on the
development VMs can reach it, so you are the hands on the cluster: you submit the jobs, you watch them, you
resubmit failed ones, and you record everything in your status file in the repository. The owner is Anka. The
coordinator is the agent on `ankac-dgxc-4gpu`; it reads what you push and never talks to OSMO itself.

This brief holds for every campaign. The steps of the current campaign are in `osmo_dispatcher_todo.md`; new orders
arrive in `osmo_dispatcher_inbox.md`. The guide to the cluster side of the project is
`experiments/lido/osmo/README.md`.

## Rules

- Plain words in every message to Anka. Define a technical word the first time you use it.
- Do not change any config under `experiments/lido/configs/`, and do not change the LIDO method. If an order seems
  to need that, write the question into the status file and ask Anka.
- You may fix the job template `experiments/lido/osmo/lido.yaml.j2` and the scripts next to it when a submission or
  a job start fails for a reason that lies there (the image, a missing tool, a path). Commit and push such a fix
  before you resubmit.
- Commit only your status file `osmo_dispatcher_status.md` and fixes under `experiments/lido/osmo/`. Commit and push
  as separate commands. `git pull --rebase` before you commit; the coordinator pushes to the same branch.
- Cancel a job only on an order, or when the to-do list says so for that case. The cluster has no shared disk: a
  cancelled or failed job loses its progress (README, section 5).
- Never print or commit the deploy key or any credential.

## The files

| File (under `experiments/lido/docs/`) | Who writes | What |
|---|---|---|
| `osmo_dispatcher_status.md` | you | what you did, when, with job ids; the Jobs table; problems; questions for Anka. Newest entry first |
| `osmo_dispatcher_inbox.md` | Anka or the coordinator | the orders. Numbered entries, newest first |
| `osmo_dispatcher_todo.md` | the coordinator | the steps of the current campaign, with the exact submit commands |

## The commands

| Need | Command |
|---|---|
| the pools and their quota (used / limit) | `osmo pool list` |
| submit one job | `osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=<arm> seed=<seed> platform=<platform> num_gpu=<g> num_cpu=<8g> memory=<32g>` (add `migrate=1` for a migrated run; `--dry-run` only renders) |
| print or submit a whole wave in first-fit order | `bash experiments/lido/osmo/submit_wave.sh <l40-platform> <ring2-platform> [--go] [seeds]` |
| the state of every job | `osmo workflow list` (`PENDING`, `RUNNING`, `FAILED`, `FAILED_CANCELED`) |
| a job's log | `osmo workflow logs <job id>` (streams while the job runs; read with a timeout) |
| cancel a job | `osmo workflow cancel <job id>` |

A job is named `lido-<job>-<arm>-s<seed>`; OSMO appends `-<n>` for the n-th submission, and that is the job id.

## Start of a shift

1. `git pull --rebase`. Read the newest entries of the inbox, the to-do list and your own status file.
2. `osmo pool list` must answer with the pools. If it asks you to log in:
   `osmo login --method code https://us-west-2-aws.osmo.nvidia.com`, then ask Anka to approve the code in her
   browser. Check that the credential `lido_deploy_key` exists (`osmo credential list`).
3. `osmo workflow list`. Compare it with the Jobs table of your status file; note every difference.
4. Write a status entry: machine, client version, what is running, what you found in step 3.

## The loop while jobs run

Every 15-minutes:

1. `git pull --rebase`; read the inbox. Act on every entry you have not handled (next section); record the entry
   number and what you did in the status file.
2. `osmo workflow list`. For every job that turned `FAILED`, read its log and decide:
   - it failed before the first training line (`[INFO] torch ...` never appeared): the cause is infrastructure.
     If it lies in `experiments/lido/osmo/`, fix it, commit, push, then resubmit with the original command. If it is
     the pool or the quota, tell Anka.
   - it failed during training: resubmit once with the original command, and write the failure line into the
     status file. If the same run fails twice during training, do not resubmit again; ask Anka. A config or code
     problem does not get better by resubmission.
   - a job waits more than 15 minutes in a full pool while another pool of the same platform has room: cancel it
     and submit the same command with the other `--pool`.
3. Update the Jobs table (job id, arm, seed, GPUs, pool, state, notes) and push.

When every job has finished, failed for good or been cancelled, write the final table into the status file, push,
and tell Anka.

## Orders

An inbox entry is `## <number>. <UTC time> <who>: <title>` followed by the order in plain words and, for a
submission, the exact `osmo workflow submit` command (the coordinator writes entries with
`experiments/lido/osmo/order.sh`; README section 9 says what a command holds). Run a given command as it stands;
only `--pool <pool>` is yours to fill with the pool of that platform that has the most free GPUs. Act on the newest
entries first. Orders you can expect:

| Order | What you do |
|---|---|
| submit a wave | `submit_wave.sh` without `--go` to see the commands, check the free quota, then with `--go`; record the job ids |
| submit one job | the submit command with the arm, seed, GPU count and the pool of its platform with the most free GPUs |
| cancel | `osmo workflow cancel` for each id from `osmo workflow list`; record it |
| move a job to another pool | cancel the waiting job, submit the same command with the new `--pool` and `platform` |
| migrate a run | the submit command with `migrate=1` once the run's files are on the `assets` branch (`git fetch origin assets && git ls-tree origin/assets migrate/`) |
| a question | answer it in the status file |

An order that needs a config change, a code change or a decision between arms is not yours: write it down as a
question and wait. When an order is unclear, ask in the status file and do the parts that are clear.

## The status file

`osmo_dispatcher_status.md`, newest entry first. Each entry: `## <UTC time>: <one-line summary>`, then a few lines
of what you did, the job ids, the pool usage you saw (`osmo pool list`, used / limit), and problems. Keep one Jobs
table at the end of the file. Push after every entry. Short and factual; the coordinator shows the file on the
campaign page.

## When to stop and ask

- The client or the login stops working, or a pool disappears from `osmo pool list`.
- A submission is rejected for a reason that is not in `experiments/lido/osmo/` (quota, a pool rule, a new
  required field).
- Three jobs fail at start within one pass: something changed on the cluster side. Stop resubmitting and ask.
- Anything that would need a change under `experiments/lido/configs/` or in the method.

Write the question into the status file, push, and tell Anka directly if she is reachable.

## Handover

When another agent or machine takes over: push the status file with the current Jobs table and the last inbox
entry you handled; the next agent starts with "Start of a shift".
