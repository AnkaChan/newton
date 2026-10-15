# Training configs of the 2026-10 campaigns

- `ablation_24h_heads12.json`: the 24-hour regime (scene_cells 32000, scene_count 96, pre_roll_max_steps 300,
  20 epochs, cosine 1.4e-4 to 1e-6, seed 73, everything else as v8) with 12 heads of width 16; the run started
  2026-10-08 21:47 UTC on ankac-dgxc-2gpu as generated/ablation_heads_20261008/heads12.
- `ablation_24h_heads6.json`: the same with the v8 head split, 6 heads of width 32 (the baseline arm, not started).

Launch: `CUDA_VISIBLE_DEVICES=<gpu> .venv/bin/python -m torch.distributed.run --nproc_per_node 1 --master_addr 127.0.0.1
--master_port <port> -m experiments.lido.train --config <config> --run-dir generated/<run>` with
NCCL_P2P_DISABLE=1 and PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (see generated/lido_v8_20261006/start.sh
on ankac-dgxc-4gpu, or experiments/lido/OVERVIEW.md section 4.1).

## The input gradient (`gradient_input`, 2026-10-10)

Anka changed how the network's physical input gradient is formed (her agent's commit eb75977db on the branch
`lido-vector-unet`, brought to this branch on 2026-10-10). `"fusion"` projects the corner gradients through the
fusion matrix, as every run up to the 2026-10-09 ablation did; `"local"` projects them onto the local modes
(2 x P_modes) without the projection solve. On float32 CUDA both now use the analytic Warp forces instead of
autograd. Rule: every new config sets `"gradient_input": "local"`; the configs of the 2026-10-09 ablation (both
waves) keep `"fusion"` so the ablation stays comparable, and a checkpoint whose config lacks the key is `"fusion"`.
The trainer refuses to resume a checkpoint under the other scheme.

## `ablation_loss/`: the loss ablation (2026-10-13)

The 60-epoch base config of `ablation_60ep/` with `gradient_input` "local", three seeds (73, 75, 76) and one loss
option per arm: `pen0`, `pen03`, `pen3` (`energy_increase_weight` 0, 0.3, 3), `penlinear` (`bounded_increase` false),
`scalefloor` (`loss_scale` "floor"), `change` (`loss_form` "change"), `floor01`, `floor10` (`loss_floor_scale` 0.1,
10), `cellweight` (`loss_body_weight` "cells"), plus `base`; `translation_cells` "all" since the restart of
2026-10-13 19:50 UTC (tag `loss2`; the first wave, tag `loss`, read the contact cells). Arms and questions: `docs/ablation_plan_20261009.md`,
section "Loss ablation". Submit through the OSMO dispatcher with `LIDO_CONFIG_SET=ablation_loss LIDO_TAG=loss`
(`osmo/README.md` section 3).

## `ablation_combo/`: the best combination at 2 and 3 layers, open-ended (2026-10-13)

`L2combo`, `L3combo`, the control `L2combo_nostatic` `L2combo_unitdir` (`correction_direction` "unit": the correction normalised
to length 1 per cell) and `L2combo_globalnorm` (Anka, 2026-10-14; `correction_direction` "global_norm": the field
normalised to RMS 1 over the body and ONE unbounded norm per body, exp of a pooled head; `translation_mode` "lognorm":
the translation's length is exp of a read-out column, no cap; seed 73 only. It replaced `L2combo_lecoscale`, LeCO's
clamped log-scale state, stopped at epoch 10 and deleted) and `L2combo_globalnorm_trans` (the same, with
`global_norm_source` "translation": the body's log norm is one more column of the translation module's read-out
instead of a head on the mean cell embedding; Anka, 2026-10-14, "make the global step length a part of the
translation net"), and `L2combo_contact_query_slots4` / `L2combo_contact_query_slots8` (`contact_pooling` "query_slots" with 4 or 8 slot
queries: the contact encoder pools a cell's tokens by learned slot queries instead of the mean and the max; Anka,
2026-10-14, "try both 4 and 8"), `L2combo_globalnorm_query_slots` (`global_norm_source` "query_slots": the body norm read by 4 learned query
slots over the body's cells instead of a mean; Anka, 2026-10-15), and `L2combo_cell_norm` (`correction_direction` "cell_norm": the unit direction per
cell with a per-cell length exp(step head), no cap, with the capless translation; Anka, 2026-10-14): the 60-epoch
base config with
`num_layers` 2 or 3, `context_window` ring1, `contact_fusion` "add", `gradient_input` "local",
`static_scene_fraction` 0.1 (0 for the control), `translation_cells` "all" (since 2026-10-13 15:50 UTC; the first wave,
tag `combo`, read the contact cells), and the open-ended schedule: constant learning rate 1.4e-4
(`schedule_epochs` 1), `max_epochs` 400, `checkpoint_interval` 20. Cooldown jobs reuse these configs with
`--override schedule_start_epoch=N schedule_epochs=6 max_epochs=N+5`. Reasons: `docs/ablation_plan_20261009.md`,
section "Combination runs"; the job scheme: `osmo/README.md` section 11.

## The learned translation's cells (`translation_cells`, 2026-10-13)

Anka, 2026-10-13: the learned global translation must read every cell of a body, not only the cells in contact,
because the translation depends on the body's whole inertia and stiffness. The v7 design (contact cells only) was
the agents' choice and was never approved. `"all"` is the default (Anka: the default must be the new behaviour);
every config written before 2026-10-13 now carries `"translation_cells": "contact"` explicitly, because its
checkpoints were trained with that cell set, and `rollout.load_network` fills in `"contact"` for a saved checkpoint
config without the key. The trainer refuses to resume a checkpoint under the other cell set.

## The default training path (`lr_schedule`, `cooldown_from_epoch`, 2026-10-13)

Anka: the constant learning rate with cooldown copies is a path of `TrainConfig`, and the default. `TrainConfig()`
now means: `lr_schedule` "constant", `max_epochs` 400 as a formality, `checkpoint_interval` 20, `cooldown_epochs` 5.
A cooldown copy is the same config with `--override cooldown_from_epoch=N`: it resumes from the main run's
`epoch_N.pt` and lowers the rate to `lr_final` over `cooldown_epochs` epochs, ending at N + 5 by itself
(`train.effective_config`). The cosine schedule stays for fixed-length runs (`lr_schedule` "cosine"); every config
written before this date carries its schedule keys explicitly, so it behaves as before.


## Defaults since 2026-10-14 22:40 UTC: the capless forms

`TrainConfig` defaults to `correction_direction` "cell_norm" (unit direction per cell, length exp of the step head,
no cap) and `translation_mode` "lognorm" (direction plus log length, no cap). Every config file in this directory
written before that time carries its own values explicitly ("squash" and "absolute", the capped forms it trained
with), so its behaviour is unchanged; a new config without the keys gets the capless forms. A saved checkpoint
config without the keys is read as "squash" / "absolute" (`rollout.load_network`), and the trainer refuses to
resume a checkpoint under a different form or mode.
