# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Training configuration: the v4 JSON key set (design spec 7.2). Unknown keys are rejected."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field

LEGACY_DROPPED_KEYS = frozenset(
    {"scale_init_fraction", "scale_growth_rate", "scale_shrink_rate", "scale_min_fraction", "direction_rms_eps"}
)
"""Keys of removed options that saved configs may still carry: the five constants of the "body_rms" form (fields
from 2026-10-13 22:00 to 2026-10-14 06:40 UTC, so every config.json and checkpoint written by code of that window
has them, the L3combo epoch-20 cooldown copy among them). `from_dict` drops them; the form itself is gone."""


@dataclass
class TrainConfig:
    # geometry and integration (SI)
    cell_counts: tuple = (10, 10, 40)
    cell_size: float = 0.025
    time_step: float = 1.0 / 300.0
    gravity: tuple = (0.0, -9.81, 0.0)
    gravity_magnitude_range: tuple = (2.0, 40.0)
    pins: str = "zmin_face"
    # network
    hidden_dim: int = 192
    edge_hidden_dim: int = 96
    num_heads: int = 6
    # A04 (2026-10-08): attention layers of the cell-graph transformer; each layer refines the edge code and passes
    # it to the next (network.Layer returns (x, e)); a one-layer checkpoint starts a deeper network with fresh
    # upper layers (network.adapt_state_dict keeps the missing parameters at their init)
    num_layers: int = 1
    # A05 (2026-10-08): the cell-graph context window (grid.NEIGHBOURHOODS): "face" the six face neighbours (7 edges
    # per interior cell), "ring1" the 3x3x3 block (27; every run up to v8), "ring2" the 5x5x5 block (125)
    context_window: str = "ring1"
    contact_hidden_dim: int = 64
    # how the contact encoder pools a cell's tokens into its 16 contact channels (network.CONTACT_POOLINGS):
    # "meanmax" the mean and the max over the tokens (every run up to 2026-10-14); "query_slots" (Anka, 2026-10-14) k learned
    # slot queries attend to the cell's tokens, their k outputs are projected to the channels (the Set Transformer's
    # pooling by attention, as the translation module's slot queries do per body); k = contact_query_slots
    contact_pooling: str = "meanmax"
    contact_query_slots: int = 4
    # how the pooled collision vector joins the cell's node features: "concat" appends it before the node encoder
    # (every run up to v8); "add" projects it to hidden_dim and adds it to the node encoder's output (Anka, 2026-10-09)
    contact_fusion: str = "concat"
    # bound of the per-process grid cache (grid.GridCache): grids of voxel bodies kept on the GPU, least recently used
    # evicted first. Unbounded before 2026-10-10: the 1-GPU runs ran out of GPU memory after 16 to 19 epochs.
    grid_cache_grids: int = 256
    target_modes: int = 7
    # V9 (Anka, 2026-10-10): the physical input gradient of the network. "fusion": the corner gradients projected
    # through the fusion matrix (every run up to the 2026-10-09 ablation); "local": the gradient projected onto the
    # local modes (2 x P_modes), no projection solve. New configs use "local"; a checkpoint without the key is "fusion".
    gradient_input: str = "fusion"
    # the correction's direction and magnitude (Anka, 2026-10-13, option 1): "squash" = raw / sqrt(1 + |raw|^2), a
    # bounded 21-vector whose norm still carries magnitude, times the per-cell step (v1 to v8); "unit" = the 21-vector
    # normalised to length 1 per cell, so the magnitude is the step head's alone (its bias starts at
    # network.UNIT_DIRECTION_STEP_BIAS, so a fresh network barely moves, as the zero-initialised squash form did)
    # "global_norm" (Anka, 2026-10-14; it replaced LeCO's clamped log-scale state of 2026-10-13): the raw field is
    # normalised to root-mean-square 1 over the body's cells, and ONE norm per body, exp of a linear head on the
    # body's mean cell embedding, scales it: positive, no cap, no state across the queries; the per-cell step head
    # and the step cap are unused in this form (Anka: a fixed upper bound limits what the physics can do).
    # "cell_norm" (Anka, 2026-10-14, "the local mode should also have a capless version"): the "unit" direction per
    # cell with a per-cell length exp(step head), positive and unbounded; the per-cell counterpart of "global_norm".
    # DEFAULT "cell_norm" since 2026-10-14 22:40 UTC (Anka: make the capless form the default); every config written
    # before carries its form explicitly ("squash"), and rollout.load_network fills "squash" into a saved checkpoint
    # config without the key
    correction_direction: str = "cell_norm"
    # cell_norm: the per-cell length of a fresh network, in cells (the step head's bias starts at its log)
    cell_norm_start: float = 0.005
    # global_norm: the norm of a fresh network, in cells (the head's bias starts at its log; the weights at zero).
    # The step cap's ramp of 2026-10-02 started at the same value (step_cap_start x max_step_size)
    global_norm_start: float = 0.005
    # global_norm: where the body's log norm comes from. "pooled": a linear head on the body's mean cell embedding
    # (network.Net.norm_head). "translation" (Anka, 2026-10-14, a second arm): one more column of the translation
    # module's read-out, which pools the body's cells by attention, sees its kinematics and the other bodies
    # (needs learned_translation); the per-cell field and the norm then share that body representation
    # "query_slots" (Anka, 2026-10-15): k learned query slots attend over the body's cell embeddings and the norm head
    # reads their k outputs; query pooling without the translation module's kinematics and cross-body layers
    global_norm_source: str = "pooled"
    global_norm_query_slots: int = 4  # query_slots: the number of learned query slots per body
    max_step_size: float = 0.05
    step_cap_start: float = 0.1  # the step cap starts at this fraction of max_step_size (Anka, 2026-10-02)
    step_cap_ramp_epochs: int = 8  # ... and reaches max_step_size after this many advancing epochs
    step_cap_gate_on_validation: bool = True  # the ramp advances only when the selection metric did not get worse
    feature_schema_version: int = 6
    edge_network: bool = True
    edge_module: str = "pair"  # "a02": edge encoder + A02 update (the trained checkpoints); "pair": one MLP on the pair
    edge_encoder_layers: int = 2  # a02: 2 = geometry MLP 24 -> 96 -> 96 (the v4 checkpoints); 1 = one linear 24 -> 96
    edge_update_hidden: int = 0  # a02: hidden width of the refinement MLP(h_i, h_j, e_ij); 0 = hidden_dim (v4)
    compile_network: bool = True  # torch.compile the cell-graph layer on CUDA (implementation only)
    # regime
    regime: str = "fixed_states"
    batch_size: int = 16
    state_count: int = 2048
    budget_cap: int = 2048
    growth_stages: tuple = ((1, 8), (2, 16), (4, 32), (8, 64), (16, 128), (32, 128))
    growth_stage_epochs: int = 2
    # the default training path (Anka, 2026-10-13): a constant learning rate, no practical epoch cap (she stops the run),
    # a checkpoint every 20 epochs, and separate cooldown copies (cooldown_from_epoch) that lower the rate to lr_final over
    # cooldown_epochs epochs from a kept checkpoint; the cosine schedule stays for fixed-length runs (lr_schedule "cosine")
    max_epochs: int = 400
    iteration_counts: tuple = (1, 2, 4, 8, 16, 32)
    # optimisation
    learning_rate: float = 1e-4
    lr_schedule: str = "constant"  # "constant" (the default path) or "cosine" over schedule_epochs (0 = max_epochs)
    cooldown_epochs: int = 5  # length of a cooldown copy: cosine from learning_rate to lr_final over this many epochs
    # > 0 makes this run a cooldown copy of another run: it resumes from that run's checkpoint of this epoch and ends
    # at cooldown_from_epoch + cooldown_epochs (train.effective_config); passed as --override cooldown_from_epoch=N
    cooldown_from_epoch: int = 0
    lr_final: float = 2.5e-5
    # linear warm-up (2026-10-07): over the run's first this many updates the rate rises from 0.1 x the epoch's cosine
    # value to that value, then the cosine schedule continues unchanged (train.learning_rate); 0 = off
    lr_warmup_updates: int = 0
    # first epoch of the cosine (2026-10-07, Anka: v8 switches to a cosine that ends at 1e-6 without a jump): the rate
    # stays at learning_rate before it and the cosine runs from this epoch over schedule_epochs epochs
    schedule_start_epoch: int = 1
    schedule_epochs: int = 0  # cosine horizon in epochs (0 = max_epochs); after it the rate stays at lr_final, so a run with a huge max_epochs is open-ended (Anka, 2026-10-02: no upper limit)
    tick_updates: int = 0  # every this many updates all ranks pause and rank 0 records a tick: running training loss and a small cheap validation (0 = off; Anka, 2026-10-02: history plotted within 3-hour epochs)
    tick_scene_count: int = 4  # held-out scenes of a tick's cheap validation
    refill_scenes: bool = True  # a rank whose scene queue runs dry before its update budget draws fresh scenes instead of idling (2026-10-03)
    weight_decay: float = 1e-6
    gradient_clip_norm: float = 1.0
    energy_increase_weight: float = 1.0
    energy_floor_scale: float = 1.0
    physical_floor: bool = True  # loss scale floor = body weight x one cell (Anka, 2026-10-02)
    bounded_increase: bool = True  # asinh on the energy-increase penalty (Anka, 2026-10-02)
    # loss ablation (Anka, 2026-10-12; validation.local_objective, body_loss_weights): the form of the energy term,
    # what it is divided by, a floor multiplier that acts in the loss only, and the weighting of the bodies
    loss_form: str = "energy"  # "energy": asinh(E_after / scale); "change": asinh((E_after - E_before) / scale)
    loss_scale: str = "before"  # "before": max(|E_before|, floor); "floor": the floor only
    loss_floor_scale: float = 1.0  # multiplies the floor inside the loss (the guards and the benchmark keep the floor)
    loss_body_weight: str = "mean"  # "mean": plain mean over the active bodies; "cells": weight by cell count
    blowup_energy_factor: float = 1e6  # a body with E > factor x floor counts as a failed (diverged) state
    # a v5 scene whose deepest contact penetration exceeds this many sample radii counts as failed and is replaced
    # (SceneRunner; 2026-10-02, after the fifth attempt's piles degraded over 128 steps without ever diverging:
    # inverted cells and penetrations of 4-8 r are not states to learn from); the pinned contact faces start at
    # about 1-1.5 r; 0 = off
    reset_penetration_r: float = 3.0
    early_stopping: bool = False
    # materials and augmentation
    youngs_modulus_range: tuple = (1e3, 1e6)
    poissons_ratio_range: tuple = (0.25, 0.49)  # lambda >= mu (Anka, 2026-10-02; 0.25 gives lambda = mu)
    density_range: tuple = (100.0, 1e4)
    damping_range: tuple = (10.0, 1000.0)
    strength_range: tuple = (0.02, 0.1)
    velocity_dt_range: tuple = (0.0, 0.1)
    perturbation_scale_range: tuple = (0.0, 1.0)
    candidate_noise_range: tuple = (0.01, 0.10)
    # probability that a step's candidate is perturbed instead of inertial (Step.noise_prob; 0.5 = the rule of the v4
    # to v8 campaigns, "50 % inertial, 50 % perturbed"); 0 = always inertial, 1 = always perturbed (2026-10-07)
    candidate_noise_prob: float = 0.5
    # contact
    contact: bool = True
    contact_plane_probability: float = 0.8
    contact_plane_height_range: tuple = (-0.15, -0.005)
    contact_max_points: int = 64
    contact_point_radius_range: tuple = (0.5, 2.0)
    contact_kappa_range: tuple = (10.0, 1000.0)
    contact_static_penetration_max: float = 0.5
    contact_beta_range: tuple = (0.0, 1.0)
    contact_mu_range: tuple = (0.0, 1.0)
    contact_max_pairs: int = 4
    contact_tokens_per_cell: int = 24
    contact_friction_epsilon: float = 0.01
    # v5 scenes (scenes_v5.py, design spec section 11): one multi-body scene per batch in a shared world frame
    scene_mode: str = "body"  # "body": one object per slot (jobs.py); "v5": one scene of free bodies per batch
    scene_cells: int = 64000  # bodies are added until the scene reaches this many cells
    body_sides: tuple = (3, 12)  # cells per axis, drawn independently per axis
    drift_speed_range: tuple = (0.1, 0.5)  # m/s scene-wide drift speed
    placement_height: float = 1.0  # m: a body's lowest point lies between 2 cells and this above the ground
    placement_gap_cells: tuple = (1, 3)  # cells between the bounding boxes of placed bodies
    pinned_body_fraction: float = 0.25  # probability that a body is clamped at one of its faces and held at its pose
    resting_body_fraction: float = 0.3  # fraction of the FREE bodies placed at rest on the ground or on a pinned body
    # static scenes (Anka, 2026-10-13): this fraction of the training scenes is entirely at rest, so the network learns
    # to keep rest: every free body resting, no drift and no body velocity, no deformation field, pinned bodies held
    # without manipulation (scenes_v5.sample_scene, eleventh seed stream; 0 = the scenes of every run so far)
    static_scene_fraction: float = 0.0
    static_face_count_range: tuple = (0, 8)  # static colliding quads per scene, U{lo..hi} (walls, ramps, slabs)
    static_face_size_cells: tuple = (2, 10)  # side lengths of a static quad, U(lo, hi) cells per side
    # scene curriculum (Anka, 2026-10-02: "start with pinned + artificial collision as in v4, add the challenging
    # part later"): every body is pinned through epoch scene_curriculum_epochs[0] (the plane and the static faces
    # are the only contacts of a moving body with fixed geometry, as in the v4 campaign), then the pinned fraction
    # falls and the resting fraction rises linearly to the values above, reached at scene_curriculum_epochs[1];
    # training scenes are drawn afresh every epoch, the held-out scenes of the full-horizon validation keep the
    # final mix (the goal), those of the cheap validation follow the epoch's mix
    scene_curriculum: bool = True
    scene_curriculum_epochs: tuple = (4, 20)
    # material band per scene (2026-10-02, after the third v5 attempt's goal scenes died by crushing): every body's
    # elastic wave speed sqrt(E / rho) is at least scene_wave_speed_min (m/s; a body falling from the 1 m column
    # lands at 4.4 m/s and the compressive strain of an impact is about speed / wave speed), the wave speeds of one
    # scene span at most the factor scene_wave_speed_band and its densities at most scene_density_band (no body is
    # crushed by a far heavier and stiffer neighbour); E and rho still cover their ranges across scenes. 0 = off
    scene_wave_speed_min: float = 15.0
    scene_wave_speed_band: float = 3.0
    scene_density_band: float = 10.0
    # pinned contact faces (Anka, 2026-10-02: "pinned + artificial collision" as in the v4 campaign): a pinned body
    # gets, with this probability, one static quad parallel to one of its unpinned faces within the reach of its
    # deformation field (gap U(0.2, 0.8) x the field clearance), so the all-pinned phase does collide; 0 = none
    pinned_contact_face_fraction: float = 0.5
    # trust region of the free bodies' centroid target (Step.translation_step_max; 2026-10-02): cells per query,
    # 0 = unbounded; nothing physical in the v5 scenes moves faster than 0.6 cells per step
    translation_step_max: float = 1.0
    translation_step_factor: float = 2.0  # the bound is at least this many times the body's inertial displacement
    # v7 (Anka, 2026-10-05; spec section 13): the free bodies' translation is a learned read-out of the contact
    # cells' embeddings (global_translation.GlobalTranslation, Step.learned_centroid_target) instead of the Newton
    # step 7.15, whose oscillation under stiff contact caused the v6 explosions. Each query adds a bounded increment
    # to the body's centroid target: at most translation_cap_factor x the per-cell step cap (cells); the slots and
    # layers size the global transformer over the per-body slot tokens
    learned_translation: bool = False
    # which cells the learned translation reads (Anka, 2026-10-13: the body's translation depends on its whole
    # inertia and stiffness, not only on the contact; the v7 choice of the contact cells alone was never approved):
    # "contact" = the cells holding a contact token (v7 to v8); "all" = every cell of the batch, static shape
    # (global_translation.all_cells). The default is the new behaviour (Anka); a checkpoint or config from before
    # 2026-10-13 carries "contact" explicitly (rollout.load_network fills it in for a saved config without the key).
    translation_cells: str = "all"
    translation_slots: int = 8
    translation_layers: int = 2
    translation_cap_factor: float = 4.0
    # what the learned head produces (Step.learned_centroid_target; Anka, 2026-10-08). "absolute": a bounded increment
    # t per body and c_t = c(x) + t, the head carries the whole translation (the v7/v8 campaigns; finding of
    # 2026-10-07: a residual t of 0.002-0.004 cells per query made resting bodies slide, since the fusion completes
    # the centroid exactly). "scaled": one scalar s per body and c_t = c(x) + s dc with dc the implicit-contact Newton
    # displacement of Step.centroid_target (exact at rest, so a resting body gets no shift whatever the head says;
    # the coupled contact Hessian for body pairs): s in (0, translation_scale_max) is a damped (s < 1) or
    # over-relaxed (s > 1) Newton step. "lognorm" (Anka, 2026-10-14, no cap): the read-out is a direction (normalised
    # to length 1) and the log of the increment's length, t = exp(raw[3]) x raw[:3] / |raw[:3]|, unbounded; the
    # length column's bias starts at log(global_norm_start). The read-out is Linear(W, 3), Linear(W, 1) or
    # Linear(W, 4), so a run that switches mode starts the read-out from its construction state when it loads its
    # checkpoint (train.py; "scaled" then is the Newton step exactly, the others t = 0).
    # DEFAULT "lognorm" since 2026-10-14 22:40 UTC (Anka: the capless form is the default); every config written
    # before carries its mode explicitly ("absolute"), and rollout.load_network fills "absolute" into a saved
    # checkpoint config without the key
    translation_mode: str = "lognorm"
    # "scaled": s = translation_scale_max x sigmoid(raw); the zero-initialised read-out gives s = this / 2, so the
    # default 2.0 starts (and restarts after a mode switch) at the exact Newton step s = 1
    translation_scale_max: float = 2.0
    # inverted quadrature points (J <= 0) use lambda = factor x max(mu, lambda_0) in the elastic energy (Anka,
    # 2026-10-02; physics.effective_lambda): the stable Neo-Hookean energy is finite at J = 0 and piles under stiff
    # contact shrank and inverted their surface cells; 0 = off
    inversion_lambda_factor: float = 10.0
    # v6 (Anka, 2026-10-02): arbitrary voxel shapes, pre-roll steps, a walled world
    body_shapes: str = "box"  # "box": the v5 cuboids; "voxel": shapes.sample_voxel_shape from a fixed per-run library
    shape_library_size: int = 2048  # voxel shapes drawn once per run from shape_library_seed; bodies pick from it
    shape_library_seed: int = 2026
    shape_cell_range: tuple = (27, 1728)  # cells per voxel shape
    # kinds of the library's shapes and their draw weights (shapes.SHAPE_KINDS: "blob" the v6 coarse-to-fine shapes,
    # "plate" a thin slab with optional holes, "ring" a closed loop, "lshape" two boxes at a right angle; 2026-10-07).
    # A shape draws its kind only when more than one kind has weight, so the default library is the v6 one shape
    # for shape and the library key stays (size, seed, cell_range); scene records carry non-default weights
    shape_kind_weights: dict = field(default_factory=lambda: {"blob": 1.0})
    pre_roll_max_steps: int = 150  # at the growth table's last stage a scene first runs U{0..this} inference-only steps
    pre_roll_queries: int = 8  # network queries per pre-roll step
    # Anka, 2026-10-06: the pre-roll stays for every scene (training starts once the scene has settled; a manipulated
    # body's motion clock starts at the first training step anyway). True skips the pre-roll of scenes that hold a
    # hanging or manipulated body (the first v8 epochs ran so; with ~110 clamped bodies per scene that exempted all).
    pre_roll_exempt_manipulated: bool = False
    # a scene that fails (non-finite energy, deep penetration) is replaced by a fresh scene that continues the same
    # job: the same K and the remaining physical steps, so the GPU process keeps its update count U and never
    # refills; off: the job is forfeited and the next queued scene loads (the v8 behaviour) (2026-10-08)
    continue_failed_jobs: bool = False
    # scenes pre-rolled per GPU process at the epoch start, beyond the queue, as ready replacements for failed
    # scenes (continue_failed_jobs): a replacement from a spare costs a scene build, not a pre-roll while the other
    # GPU processes wait; past the spares a replacement pre-rolls inline (2026-10-08)
    spare_scene_count: int = 0
    world_well: bool = True  # four static walls around the placement footprint; the ground plane stays the floor
    well_margin_cells: float = 2.0  # the walls stand this many cells outside the footprint
    well_height_m: float = 1.5
    # pinned beams (v7; Anka, 2026-10-05: "add a bit of pinned example to the training set", after the v6 model lost
    # accuracy on the clamped-beam material tests of fem_accuracy, the 10 x 10 x 40 beam clamped at one end face):
    # with probability beam_fraction a body is drawn as a beam instead of its box or voxel shape (scenes_v5, own
    # seed stream; 0 = none, the generator of v5/v6 bit for bit). A beam is a box of beam_sides cells per axis (two
    # cross-section ranges and the length range, U{lo..hi} each; the long axis is z of the body lattice, the axis of
    # the test beam, so the length range covers its 40 cells and the cross-section ranges its 10 x 10), clamped at
    # one end face whatever the scene mix's pinned fraction: beam_pin "end" picks zmin_face or zmax_face uniformly
    # (the test beam is clamped at zmin_face and driven or loaded at zmax_face; both ends in the data keep the body
    # frame unbiased), or names one of the two end faces. A beam counts its full cell count against scene_cells
    beam_fraction: float = 0.0
    beam_sides: tuple = ((4, 10), (4, 10), (20, 40))
    beam_pin: str = "end"
    # pin selection and pinning modes (Anka, 2026-10-06: "more subtle pinning point selection and pinning", after the
    # beam-test regression traced to the data; pinning.py): every pinned body (the beams included) draws its pin
    # spec from pin_mode_weights over pinning.PIN_MODES (face, patch, strip, points, two_patches) and its
    # manipulation from manipulation_weights over pinning.MANIPULATIONS (held, hanging, translate, rotate,
    # separate), each from its own seed stream of scenes_v5. The defaults, all weight on "face" and on "held",
    # reproduce the v5/v6/v7 scenes bit for bit (the whole-face clamp held at its pose)
    pin_mode_weights: tuple = (1.0, 0.0, 0.0, 0.0, 0.0)
    manipulation_weights: tuple = (1.0, 0.0, 0.0, 0.0, 0.0)
    scene_count: int = 64  # fixed scenes per epoch
    validation_scene_count: int = 8
    validation_full_scene_count: int = 2
    # validation and selection
    validation_count: int = 64
    validation_iterations: int = 8
    validation_interval: int = 1
    validation_full_count: int = 16
    validation_full_interval: int = 1
    validation_full_iterations: int = 8
    validation_full_steps: int = 128
    selection_source: str = "full_horizon"
    # run
    seed: int = 73
    device: str = "cuda"
    log_every: int = 50
    checkpoint_interval: int = (
        20  # epoch_NNNN.pt every this many epochs (the cooldown copies and the benchmarks read them)
    )
    checkpoint_minutes: float = 0.0  # rank 0 also rewrites checkpoints/latest.pt every this many minutes inside an epoch (a resume replays the epoch); 0 = off (Anka, 2026-10-02: epochs of 3 h)
    verbose: bool = True
    # accepted legacy keys of the v4 JSON (ignored)
    hops: tuple = (1,)
    query_chunk_size: int = 128
    pool_multiplier: int = 4
    queries_per_epoch: int = 8192
    stage_epochs: int = 10
    stage_patience: int = 2
    stage_descent_rate: float = 0.8
    stage_max_epochs: int = 20
    physical_step_counts: tuple = (8, 16, 32, 64, 128)
    validation_physical_steps: int = 8
    validation_physical_iterations: int = 2
    cpu_threads: int = 2
    preparation_workers: int = 2
    plateau_min_final_stage_epochs: int = 20
    updates_history_limit: int = 8192
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.gradient_input not in ("fusion", "local"):
            raise ValueError(f"gradient_input must be 'fusion' or 'local', got {self.gradient_input!r}")
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError(f"lr_schedule must be 'constant' or 'cosine', got {self.lr_schedule!r}")
        if self.global_norm_start <= 0.0:
            raise ValueError(f"global_norm_start must be > 0 (cells), got {self.global_norm_start}")
        if self.cell_norm_start <= 0.0:
            raise ValueError(f"cell_norm_start must be > 0 (cells), got {self.cell_norm_start}")
        if self.contact_pooling not in ("meanmax", "query_slots"):
            raise ValueError(f"contact_pooling must be 'meanmax' or 'query_slots', got {self.contact_pooling!r}")
        if self.contact_query_slots < 1:
            raise ValueError(f"contact_query_slots must be >= 1, got {self.contact_query_slots}")
        if self.global_norm_source not in ("pooled", "translation", "query_slots"):
            raise ValueError(
                f"global_norm_source must be 'pooled', 'translation' or 'query_slots', got {self.global_norm_source!r}"
            )
        if self.global_norm_query_slots < 1:
            raise ValueError(f"global_norm_query_slots must be >= 1, got {self.global_norm_query_slots}")
        if self.global_norm_source == "translation" and (
            self.correction_direction != "global_norm" or not self.learned_translation
        ):
            raise ValueError(
                'global_norm_source "translation" needs correction_direction "global_norm" and learned_translation'
            )
        if self.cooldown_from_epoch < 0 or self.cooldown_epochs < 1:
            raise ValueError("cooldown_from_epoch must be >= 0 and cooldown_epochs >= 1")

    @staticmethod
    def from_dict(d: dict) -> TrainConfig:
        names = {f.name for f in dataclasses.fields(TrainConfig)} - {"extra"}
        unknown = sorted(set(d) - names - LEGACY_DROPPED_KEYS)
        if unknown:
            raise KeyError(f"unknown config keys: {unknown}")
        kwargs = {}
        for f in dataclasses.fields(TrainConfig):
            if f.name in d:
                v = d[f.name]
                kwargs[f.name] = tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v
        return TrainConfig(**kwargs)

    @staticmethod
    def load(path: str) -> TrainConfig:
        with open(path) as f:
            return TrainConfig.from_dict(json.load(f))

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d.pop("extra")
        return d

    @property
    def K_values(self) -> tuple:
        return tuple(int(k) for k in self.iteration_counts)
