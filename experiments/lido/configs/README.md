# Training configs of the 2026-10 campaigns

- `ablation_24h_heads12.json`: the 24-hour regime (scene_cells 32000, scene_count 96, pre_roll_max_steps 300,
  20 epochs, cosine 1.4e-4 to 1e-6, seed 73, everything else as v8) with 12 heads of width 16; the run started
  2026-10-08 21:47 UTC on ankac-dgxc-2gpu as generated/ablation_heads_20261008/heads12.
- `ablation_24h_heads6.json`: the same with the v8 head split, 6 heads of width 32 (the baseline arm, not started).

Launch: `CUDA_VISIBLE_DEVICES=<gpu> .venv/bin/python -m torch.distributed.run --nproc_per_node 1 --master_addr 127.0.0.1
--master_port <port> -m experiments.lido.train --config <config> --run-dir generated/<run>` with
NCCL_P2P_DISABLE=1 and PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (see generated/lido_v8_20261006/start.sh
on ankac-dgxc-4gpu, or experiments/lido/OVERVIEW.md section 4.1).
