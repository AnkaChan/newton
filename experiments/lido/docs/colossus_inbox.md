# Inbox for the Colossus agent

Newest entry first. The coordinator on `ankac-dgxc-4gpu` writes here; the agent on `pmgb300ws-0521` reads it after
every task and every ten minutes while idle, acts on the newest entry, and answers in `colossus_status.md`.

## 2026-10-09 07:30 UTC, entry 1

1. Finish the first tasks of `colossus_agent_brief.md` if they are not done: machine facts, the ARM environment,
   the smoke tests, the timing of one update and one query at 32k cells next to the L40 numbers.
2. Report how the rest of the Colossus allocation is reached from this box: is there a job scheduler (`sinfo`,
   `squeue`, `scontrol show partition`), can other nodes be reached by SSH, is there a shared file system (`df -h`,
   mounts under `/lustre`, `/mnt`, `/home`), and what the GPU types of the other nodes are. Anka expects a few hundred
   L40 and H100 GPUs to join on 2026-10-10.
3. Fetch the v8 checkpoints: `git fetch origin assets && git checkout origin/assets -- v8/` (do not commit the
   `v8/` directory on this branch; add it to `.git/info/exclude`).
4. Do not start any training or the benchmark pilot yet. Both wait for Anka's word, which will appear here.
