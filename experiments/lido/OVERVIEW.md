# LIDO: the learned intrinsic hex solver. Overview for agents

Written 2026-10-08 from the code in `experiments/lido/`, its tests, the design spec
`docs/superpowers/specs/2026-09-30-lido-rewrite-design.md` and the derivation note
`notes/fusion-integrator-derivation.md`. Every claim below was checked against the code at commit
`8e982a5a`. Section 7 lists the places where the code and a document disagree.

**Updated 2026-10-10 22:20 UTC.** Section 8 lists every change since 2026-10-09 (new options, a memory fix, the
ablation waves, the benchmark); section 9 explains how to use the OSMO cluster through the dispatcher agent.
Sections 1 to 7 describe the v8 code and are still true unless section 8 says otherwise. Section 10 describes the
evaluation benchmark.

Terms used throughout:

- **Cell**: one hexahedral element of a body. **Corner**: a shared mesh vertex. A body is a lattice of unit cells.
- **Physical step**: one implicit Euler time step of length `dt`. **Query**: one network call plus one fusion inside a
  step. A step runs `K` queries.
- **Candidate**: the current guess `x` of the corner positions at the end of the step.
- **Pinned corner**: a corner with a prescribed position. **Free body**: a body with no pinned corner.
- **Scene**: one batch of bodies in one world frame with contact between them. v5 scenes are the current training data.

## 1. The idea in one page

**Problem.** Simulate hexahedral FEM solids with contact by implicit Euler. One step solves

    Phi_n(x) = (1 / (2 dt^2)) (x - y_n)^T M (x - y_n) + E(x; x_n)  ->  min,     derivation eq. 2.2
    y_n = x_n + dt v_n + dt^2 g                                                 derivation eq. 2.1

where `E` is the elastic plus damping plus contact energy and `M` the lumped mass. A stationary point of `Phi_n`
is a backward Euler step, derivation Proposition 2.1. Newton or gradient iterations on `Phi_n` are the classical
inner loop. LIDO replaces that inner loop by a learned iteration: `K` queries per step, each query a network
proposal plus one linear solve.

**Why per-cell local predictions plus one global fusion.** The network sees each cell in its own frozen rotation
frame and proposes a change of the cell's 21 deformation modes, three axis vectors and four warping vectors, see
`hex.py:10`. Per-cell proposals are rotation invariant and cheap. They do not agree at shared corners. One weighted
least-squares solve, the fusion, finds the single corner displacement `d` that fits all per-Gauss-point target
increments, derivation eq. 8.5. The fusion matrix `K = B^T W B` is constant per grid shape and factors as
`I_3 (x) K_s`, so one scalar solve serves all three coordinates, `fusion.py:6`. The fusion adds no spurious fixed
points: the projected gradient the network receives is zero exactly where `grad Phi_n` is zero, derivation
Proposition 5.1. The scheme is a learned local-global iteration in the sense of projective dynamics, derivation
Remark 3.3.

**Why the training needs no ground truth.** The loss is the incremental potential itself. After a query the code
evaluates `E_after = Phi_n(x + d)` on the fused candidate, with autograd through the fusion solve, and minimises

    loss = asinh(E_after / scale) + w asinh(relu((E_after - E_before) / scale)),
    scale = max(|E_before|, floor), detached                                     validation.py:40

One query is one training update. Candidates and history are carried detached from query to query, so each update
sees a fresh physics problem the previous queries produced. Training data are random bodies, materials, poses and
contact scenes drawn from seeds; no reference solver runs. The energy at the fused shape also gives the gradient
feature of the next query, so one energy pass per query covers both, spec section 4.1.

**What the solver is today.** One radius-one graph transformer block of width 192, 6 heads, over cell tokens,
`network.py`. Contact enters as per-pair tokens pooled per cell. Free bodies get their rigid translation from a
separate target: a Newton step on the centroid, or since v7 a learned read-out of the contact cells,
`global_translation.py`. Training runs on 128k-cell scenes of about 300 voxel bodies in a walled world with a
ground plane, `scenes_v5.py`. Inference replays one CUDA graph per query, `capture.py`.

## 2. The method

### 2.1 Discretisation and units

Inside the solver every body is in normalised units: cell size `h = 1`, time step `dt = 1`, and one reference
shear modulus `mu_norm = 1`, `units.py:24`. In body mode each body is its own unit. In a v5 scene all bodies share
`mu_ref`, the geometric mean of their shear moduli, so pair reactions between bodies of different stiffness are
consistent, `structs.py:37`, `scenes_v5.py:1191`. The material record `Material` holds the dimensionless groups:
`lam = lambda / mu`, `rho = rho h^2 / (mu dt^2)`, `eta = eta / (mu dt)`, `g = g dt^2 / h`, contact `ke = ke / (mu_norm h)`,
`kd`, `mu_f`, `kappa = ke / (E h)`, `beta = kd / (ke dt)`, plus the loss floor, `structs.py:35`. SI conversion:
energy times `mu_norm h^3`, force times `mu_norm h^2`, `units.py:142`.

The hex is trilinear with 8 Gauss points, weights 1/8, `hex.py:67`. The 21 modes of a cell are
`m_v = sum_k P_MODES[v,k] x_k`, mode order `alpha^1, alpha^2, alpha^3, omega^12, omega^13, omega^23, omega^123`,
derivation eq. 8.2, `hex.py:85`. The first three modes are the columns of the centre deformation gradient `F_c`.
`Gamma_q` maps the 21 modes to `vec F(xi_q)` at every Gauss point, derivation eq. 8.4, `hex.py:117`.

### 2.2 The per-cell transformer

Every query recomputes the cell frame `R_c`, the closest proper rotation of `F_c`, with a float32 Warp kernel:
Jacobi eigen-solve of `F^T F`, a reflection for inverted cells, a 6-step scaled Newton polar iteration, and a
tie-break with the body's reference frame `R_ref` built from three reference corners, `frames.py`, `grid.py:393`.
Frames are detached constants.

Node input, 142 values plus 17 contact channels, `features.py:58`: the 21 current modes, the inertial offset
`m(Y) - m(x)`, the physical change `m(x) - m(X_prev)`, the projected gradient divided by its per-body RMS and
clipped to +-10, the previous gradient and the previous achieved update from the history, 6 exposed-face flags, 8
fixed-corner flags, `log RMS`, and a history-valid flag. All vectors are rotated into the cell frame.

Edges are the radius-one neighbourhood, up to 27 cells including self, as a flat list sorted by destination with
CSR offsets, `grid.py:146`. Edge geometry, 24 values: rest offset, current offset in the receiver frame,
`R_i^T R_j`, `R_i^T F_j`, `features.py:95`. Two edge modules exist, `network.py:7`:

| `edge_module` | Edge code `e_ij` | Used by |
|---|---|---|
| `a02` | geometry encoder 24 -> 96, then inside the layer `e += MLP(h_i, h_j, e)` with a zero-initialised last layer | v4, parity, v8 with `edge_encoder_layers 1` and `edge_update_hidden 96` |
| `pair` | one MLP on geometry 24, receiver modes 21, sender modes `R_i^T m_j` 21 -> 96 -> 96; no hidden states | v5, v6, v7 |

The layer, `network.py:199`: pre-LayerNorm, FiLM scale and shift on both branches from the 7 conditioning
channels `log1p lam, log rho, log1p |g|, log1p eta, log1p kappa, beta, mu_f`, `units.py:120`; attention over the
edge list with a per-head score bias `edge_bias(e)` and an edge value `U e` aggregated with the attention weights
and applied once per cell, `network.py:235`; FFN of width 4W. The attention primitive is `csr_attention`, a torch
reference and Warp kernels with a hand-written backward, `csr_attention.py`.

Contact tokens, 23 channels per detected pair in the owning cell's frame, `contact.py:826`: sample position,
partner point, partner normal, `gap / r`, approach rate, partner radius ratio, `log1p kappa`, `beta`, `mu_f`, a
kind one-hot for plane, static partner, other body, a self flag, and the v7 channels `log(M_partner / M_owner)`
and the partner velocity. `ContactEncoder` runs attention within each cell's token range, pools mean and max, and
emits 16 zero-initialised channels plus `count / 24`, `network.py:112`.

### 2.3 The 21 mode targets and the per-cell step head

The output layer, `network.py:337`: `corr = raw / sqrt(1 + |raw|^2)`, a bounded 21-vector in the cell frame, and
`step = step_cap sigmoid(step_head(y))`, one scalar per cell. Both heads are zero-initialised, so a fresh network
leaves the candidate at `Y`. The world-frame mode increment is `dm = R (step corr)`, `step.py:216`.

`step_cap` is a non-persistent buffer, `network.py:275`. The trainer ramps it per epoch,

    cap = max_step_size (start + (1 - start) min(1, advanced / ramp_epochs)),      train.py:71

with `start 0.1`, `ramp_epochs 8`, and `advanced` counting only epochs whose selection metric did not get worse,
`train.py:367`. The cap the weights trained with is saved in the checkpoint and restored at inference,
`rollout.py:82`. The method's own cap is `max_step_size 0.05` cells per query.

### 2.4 The least-squares fusion

Targets: `dF_cq = Gamma_q dm_c`, `hex.py:169`. The fusion solves

    d = argmin_d 1/2 sum_c sum_q w_q |G_cq d - vec dF_cq|^2,  d_p = prescribed,       derivation eq. 8.5
    K_ff d_f = B_f^T W dF - K_fp d_p,  K = B^T W B = I_3 (x) K_s                     derivation eq. 3.6, fusion.py:6

`K_s` is one scalar matrix per grid shape, assembled from an identical 8x8 cell block, `fusion.py:50`. Solvers:

| Factor | Grid | Method | Notes |
|---|---|---|---|
| `KronFactor` | box with one lattice face pinned, both faces of one axis, or no pins | fast diagonalisation of the Kronecker sum `Kx (x) My (x) Mz + ...` | exact, no stored factor, `fusion.py:102`; the pseudo-inverse for a free box |
| `SparseFactor` | any cell table, any pins | cuDSS through nvmath-python | `fusion.py:330`; not bitwise reproducible between calls |
| `MultigridFactor` | any | Chebyshev-Jacobi V-cycle PCG, 8 fixed iterations, Warp kernels | `multigrid.py`; CUDA-graph safe; wins above about 600k free corners |
| `DenseFactor` | any | stored dense inverse | test reference, `fusion.py:364` |
| `BatchedKron` | all grids Kron-solvable | one padded Kron chain for the whole batch | v5 box scenes, `fusion.py:388` |
| `BatchedSparse` | otherwise, CUDA | one cuDSS factorisation of the block-diagonal matrix of all bodies | v6+ voxel scenes, `fusion.py:455` |

`Fusion(solver="auto")` picks Kron for box grids, cuDSS up to `sparse_max_free 300000` free corners, multigrid
beyond, dense on the CPU, `fusion.py:561`. `Fusion(batched=True)` is the training default for v5 scenes,
`train.py:219`. Autograd through the solve is the adjoint solve. The projected gradient the network receives is
`Gamma^T W B K_ff^-1 gX_free` per cell, derivation eq. 5.2, `fusion.py:672`.

### 2.5 Pinned corners and free bodies

Pinned corners are eliminated exactly. `Step.prepare` sets `Y = X` on pinned rows, `step.py:384`; `advance`
writes prescribed positions and velocities there, `step.py:485`. Pin sets are whole lattice faces, patches, strips,
points or two opposite patches, and they may move: held, hanging, translate, rotate, separate, `pinning.py:14`.
`Batch.prescribed` builds the prescribed positions per step from the body's manipulation spec, `batch.py:361`.

Without pins `K` is singular on the three translations and the right-hand side is orthogonal to them, so the
fusion cannot move the centroid, derivation eq. 7.1. The shape solve runs translation free: the Kron pseudo-inverse,
or one reference corner fixed as a Dirichlet node for the other factors, `fusion.py:90`. `fuse` then completes
each free body with the rigid translation

    t = c_t - c(x_k) - c(d_hat),  so that  c(x_k + d) = c_t exactly,                derivation eq. 7.21, fusion.py:600

Blending toward the inertial target alone would make the centroid fall freely through contact, derivation section
7.3. The centroid target `c_t` therefore comes from the contact force of the current candidate. Three choices,
`step.py:48`:

| `translation` | Target | Reference |
|---|---|---|
| `picard` | `c_rig = c_n + cdot_n + g + F_con(x_k) / M_tot` | eq. 7.11; contracts only when `sum_active ke / M_tot < 1`, eq. 7.13 |
| `implicit_contact` | Newton step `(M_tot I + sum_active ke n n^T) dc = -r_tr(c(x_k))`, `r_tr = M_tot (c - c_n - cdot_n - g) - F_con` | eq. 7.14, 7.15; with body pairs one coupled `3O x 3O` solve, `contact.py:798`; trust region `max(translation_step_max, factor x inertial displacement)`, `step.py:348` |
| `learned` | from `GlobalTranslation`, v7 | spec section 13; two modes below |

`translation_options(cfg)` maps a config to these keyword arguments, `step.py:123`: `learned` when
`cfg.learned_translation`, else `implicit_contact`.

The learned head, `global_translation.py`: tokens are the final cell embeddings of the cells that hold a valid
contact token, plus 18 kinematic values in the body frame; 8 learned slot queries pool them per body; 2 dense
transformer layers over all slots of the scene with a learned same-body bias; one read-out query per body; a
zero-initialised final linear. Modes, `step.py:239`:

- `absolute`: raw `[O,3]`, `t = R_ref raw / sqrt(1 + |raw|^2) x translation_cap_factor x step_cap`, `c_t = c(x_k) + t`.
  A fresh head gives `t = 0` and the inertial target. This is what v7 and v8 trained.
- `scaled`: raw `[O,1]`, `s = translation_scale_max sigmoid(raw)`, `c_t = c_newton + (s - 1) dc` with `dc` the
  implicit-contact Newton displacement. A zero read-out gives `s = 1`, the Newton step bitwise. A body at rest has
  `dc = 0` and no value of `s` moves it. Added 2026-10-08, commit `8e982a5a`.
- `lognorm`: raw `[O,4]`, `t = R_ref exp(raw[3]) raw[:3] / sqrt(|raw[:3]|^2 + eps^2)`, `c_t = c(x_k) + t`, no cap
  (Anka, 2026-10-14). The length column's bias starts at `log(global_norm_start)`; a fresh head gives `t = 0`.

The contact-cell set has a data-dependent shape, so the learned path synchronises with the host and cannot be
CUDA-graph captured, `global_translation.py:89`, `rollout.py:210`.

### 2.6 The contact model

Detection runs once per physical step on the step-start shape `X` with a velocity margin, and the pair list is
frozen for the `K` queries, `contact.py:271`. Samples are the exposed face centres with radius `r = 0.5 h`. Partners
per sample: the body's ground plane, and the nearest `M_PAIR = 4` of static discs, the scene's static quads, and
the other bodies' surface meshes. A partner is kept when its normal opposes the face normal and the surface
distance minus `r` is below the margin `r + |v_s|`, or `r + |v_s - v_face|` for a body partner. Body partners
come from a `wp.Mesh` per body and `mesh_query_point_sign_parity`, so the sign stays right under penetration,
`contact.py:351`. Static faces are two-sided quads queried with `mesh_query_point_no_sign`, `contact.py:423`.

Pair energies, `contact.py:694`, with `d = r - gap` the penetration depth and `delta` the step displacement
relative to the partner's material point:

    E_n = ke/2 relu(d)^2
    E_d = kd/2 relu(-n . delta)^2 [d > 0]
    E_f = mu_f f_n f0(|u|),  f_n = ke relu(d) detached,  u = delta - (n . delta) n,
    f0(y) = -y^3 / (3 eps^2) + y^2 / eps + eps / 3 for y < eps, else y

For a body pair the partner point is rebuilt every query from the partner's current corners with held closest-point
weights, so the gradient reaches both bodies and the forces are equal and opposite, `contact.py:18`. A Warp kernel
evaluates the pair energies on float32 CUDA in the capacity layout, `contact_kernel.py`; the torch path is the
reference and the training path. `active_stiffness` and `translation_hessian` give the Picard constant and the
translational contact Hessian for the centroid target, `contact.py:776`, `contact.py:798`.

### 2.7 The incremental potential and the loss

Per object in normalised units, `physics.py:130`:

    E = sum_c mu_scale sum_q w_q [ psi(F_cq) + 0.5 eta |F_cq^T F_cq - C_prev_cq|^2 ]
      + sum_i 0.5 rho m_i |x_i - Y_i|^2  (pinned rows 0)
      + E_contact
    psi(F) = 0.5 (I_C - 3) + 0.5 lam_nh (J - 1)^2 - (J - 1),  lam_nh = lam/mu + 1     physics.py:78, ADR 0002

The damping is the VBD metric damping against the step-start shape. At inverted quadrature points, `J <= 0`, the
code stiffens `lam` to `inversion_lambda_factor x max(1, lam)`, default 10, `physics.py:67`. A Warp kernel computes
elastic and damping energy and gradient on float32 CUDA, `energy_kernel.py`; the fused inference pass adds inertia
and contact in three launches.

Loss per object, `validation.py:40`, with `scale = max(|E_before|, floor)` detached and `bounded_increase True`:

    loss = asinh(E_after / scale) + energy_increase_weight asinh(relu((E_after - E_before) / scale))

The floor, `units.py:61`: the float32 round-off floor `c eps32 (V (lam + 2 mu + eta/dt + rho h^2/dt^2) + ke r^2 S)`
or, with `physical_floor True`, at least the work of lifting the body by one cell, `rho V |g| h`. Idle slots and
non-finite rows are masked out of the batch mean, `train.py:298`. Gradient clipping at norm 1; a non-finite norm
skips the optimizer step, `train.py:304`.

### 2.8 The training regime

Fixed-state epochs, `jobs.py`. In v5 scene mode one job is one scene with seed = scene index and a budget `(K, H)`:
`H ~ U{1..H_max}`, `K` uniform over the powers of two `<= K_max` with `K H <= budget_cap 2048`, `jobs.py:34`. The
growth table `(1,8) (2,16) (4,32) (8,64) (16,128) (32,128)` advances every `growth_stage_epochs`, `jobs.py:22`. Jobs
go to ranks by longest-processing-time assignment on `K H`, one scene per rank at a time, so a rank's update count
is its sum of `K H`, `jobs.py:62`. A rank whose queue runs dry draws refill scenes, `runner.py:441`.

One scene per rank, `runner.SceneRunner`: every update serves one query of the scene; after `K` queries
`Step.advance` moves the state; after `H` steps the next scene loads. Guards: a non-finite or exploded energy,
`blowup_energy_factor 1e6 x floor`, or a penetration deeper than `reset_penetration_r 3` sample radii fails the
scene and loads the next, `runner.py:514`. Candidates: with probability `candidate_noise_prob 0.5` the inertial
`Y` plus a multiscale noise field of RMS `U(0.01, 0.10)` cells, else `Y`, `step.py:424`; a free body's noise keeps
the centroid. Scenes are drawn fresh every epoch, seed `epoch x 2^20 + index`, `scenes_v5.py:179`.

v5 scenes, `scenes_v5.py`: bodies of random size, material, pose and velocity until `scene_cells`; boxes or voxel
shapes from a per-run library of 2048 shapes, `shapes.py`; a scene-wide drift; a ground plane; static quads,
walls of a well, and pinned contact faces near clamped bodies; a per-scene material band on density and wave speed;
pinned bodies with pin specs and manipulations; resting bodies placed at the contact gap; pinned beams. A scene
curriculum pins every body through `scene_curriculum_epochs[0]` and ramps to the final mix, `scenes_v5.py:166`.

Pre-roll, `runner.py:325`: at the growth table's last stage every scene of the rank's queue first runs
`n ~ U{0..pre_roll_max_steps}` inference-only steps of `pre_roll_queries` queries with the epoch-start weights, before
the first training update of the epoch. The settled state is kept on the host and restored at `load`. A guard trip
truncates the pre-roll 15 steps earlier instead of dropping the scene.

Optimizer: AdamW, cosine learning rate by epoch from `learning_rate` to `lr_final` over `schedule_epochs`, starting at
`schedule_start_epoch`, optional linear warm-up over the run's first updates, `train.py:45`. DDP with one process
per GPU and `broadcast_buffers=False`; the loss keeps every parameter in the graph on every update, which DDP
requires, `fusion.py:656`, `network.py:143`, `global_translation.py:211`. Validation at every epoch boundary on rank
0: a cheap check of `validation_scene_count` held-out scenes for one step of `validation_iterations` queries, and a
full-horizon check of `validation_full_scene_count` scenes for `K = min(K_max, 8)`, `H = H_max` steps plus a
momentum-drift check on a contact-free copy, `validation.py`. Selection: the mean final free-corner force residual
of the full-horizon scenes, eligible only when every scene survived, `report.py:396`. Checkpoints `latest.pt`,
`epoch_XXXX.pt` every `checkpoint_interval`, `best_validation.pt`, and `latest.pt` every `checkpoint_minutes` inside
an epoch, `train.py:291`.

### 2.9 Key equations and where they live

| Quantity | Plain-text form | Derivation | Code |
|---|---|---|---|
| Inertial prediction | `Y = X + V + g` with `dt = 1` | eq. 2.1 | `step.py:383` |
| Incremental potential | `Phi = 1/2 (x - Y)^T M (x - Y) + E` | eq. 2.2 | `physics.py:130` |
| Fusion normal equations | `K_ff d_f = B_f^T W dF - K_fp d_p` | eq. 3.6, 8.5 | `fusion.py:600` |
| Separability | `K = I_3 (x) K_s` | spec 1b | `fusion.py:6` |
| Projected gradient | `W B K_ff^-1 grad Phi` | eq. 5.2 | `fusion.py:672` |
| Mode map | `vec F(xi_q) = Gamma_q m` | eq. 8.4 | `hex.py:169` |
| Truncation drift | `|delta_n| <= dt^2 |r_n| / m_min`, linear in the horizon | eq. 6.7, 6.8 | residual metric, `physics.py:168` |
| Rigid target | `c_rig = c_n + cdot_n + g + F_con / M_tot` | eq. 7.11 | `step.py:313` |
| Picard constant | `sum_active ke / M_tot` | eq. 7.13 | `contact.py:776` |
| Translation residual | `r_tr = M_tot (c - c_n - cdot_n - g) - F_con` | eq. 7.14 | `step.py:67` |
| Centroid Newton step | `(M_tot I + sum ke n n^T) dc = -r_tr` | eq. 7.15 | `step.py:344` |
| Centroid completion | `t = c_t - c(x_k) - c(d_hat)` | eq. 7.21 | `fusion.py:635` |
| Contact law | `E_n, E_d, E_f` of section 2.6 | contact note section 5 | `contact.py:694` |
| Loss | `asinh(E_a / s) + w asinh(relu((E_a - E_b) / s))` | spec section 11 | `validation.py:40` |
| Step cap ramp | `cap = max (start + (1 - start) min(1, adv / ramp))` | spec section 11 | `train.py:71` |

## 3. The implementation map

### 3.1 Modules

| Module | Lines | What it holds | Main entry points |
|---|---|---|---|
| `__init__.py` | 4 | package docstring | |
| `hex.py` | 176 | unit hex constants: corner order, Gauss points, `P_MODES`, `GAMMA`, `HexConstants` cache | `modes`, `gauss_deformation`, `modes_to_gauss` |
| `grid.py` | 405 | `Grid` topology of one body: corners, cells, pins, CSR edge list, exposed faces, samples; `GridCache`; `reference_rotation` | `Grid.build`, `Grid.from_voxels`, `GridCache.get`, `GridCache.get_voxel` |
| `structs.py` | 254 | data classes `Job`, `Material`, `ContactScene`, `Pairs`, `Group`, `QueryOutput`, `Features`, `NetOutput`, `FailureRecord`, `SceneSpec` | |
| `units.py` | 154 | SI to normalised units, the loss floor, the 7 conditioning channels | `material_from_si`, `reference_modulus`, `conditioning`, `energy_scale`, `force_scale` |
| `batch.py` | 400 | the flat `Batch`: concatenated objects, layout tensors, state, step constants, pinning records | `Batch.build`, `relayout`, `release`, `set_pinning`, `prescribed`, `advance_prescribed` |
| `physics.py` | 289 | incremental potential, deterministic segment sums, residual, centroid, edge-ratio and rest-bias diagnostics | `energy`, `energy_and_grad`, `residual`, `centroid`, `total_mass`, `resting_translation_bias` |
| `energy_kernel.py` | 346 | Warp elastic and damping kernel as an autograd Function; the fused inference pass | `elastic_damping_warp`, `energy_and_grad_warp`, `energy_and_grad_warp_deterministic` |
| `frames.py` | 120 | Warp kernel for the closest proper rotation per cell | `frames` |
| `fusion.py` | 707 | the least-squares fusion and its solvers, batched variants, centroid completion, projected gradient | `Fusion.fuse`, `Fusion.project_gradient`, `Fusion.factor`, `KronFactor`, `SparseFactor`, `BatchedKron`, `BatchedSparse` |
| `multigrid.py` | 482 | geometric multigrid PCG factor on the voxel lattice | `MultigridFactor` |
| `multigrid_kernel.py` | 273 | Warp CSR kernels fused with the vector updates of the cycle | `kernels`, `WarpOps` |
| `contact.py` | 907 | detection, pair geometry, pair energies, contact force, pair stiffness, tokens, penetration | `detect`, `contact_energy`, `contact_force`, `active_stiffness`, `translation_hessian`, `contact_tokens`, `penetration` |
| `contact_kernel.py` | 560 | Warp pair-energy kernel and the mesh-query kernels | `contact_energy_warp`, `pair_geometry_warp`, `launch_body_query`, `launch_static_query` |
| `features.py` | 166 | node, edge and token features; widths pinned | `features`, `node_features`, `edge_features`, `pack`, `unpack` |
| `csr_attention.py` | 581 | Warp CSR attention with aggregated edge code, custom op and autograd Function | `csr_attention_warp`, `CSRAttention` |
| `network.py` | 438 | `Net`: contact encoder, node encoder, edge modules, FiLM layer, heads; state-dict adaptation | `Net.from_config`, `Net.forward`, `Net.compile_layers`, `adapt_state_dict`, `csr_attention` |
| `global_translation.py` | 245 | the v7 learned translation head | `GlobalTranslation`, `contact_cells`, `READOUT_WIDTHS` |
| `step.py` | 492 | the solver step: prepare, query, commit, advance; centroid targets | `Step`, `translation_options`, `translation_residual` |
| `augment.py` | 188 | multiscale random fields for initial states and candidate noise | `Augmenter.initial_states`, `candidate_noise`, `candidate_noise_all` |
| `scenes.py` | 165 | body-mode contact scenes: plane and static discs; the kappa load floor | `sample_contact_spec`, `scene_from_spec`, `contact_stiffness_floor` |
| `scenes_v5.py` | 1275 | v5 scene generator and realisation; pins, resting, beams, static faces, well, material band | `sample_scene`, `held_out_scene`, `realise`, `scene_mix`, `scene_summary`, `apply_pinning` |
| `shapes.py` | 414 | voxel shape sampling and the per-run `ShapeLibrary` | `sample_shape`, `shape_library`, `face_counts` |
| `pinning.py` | 330 | pin selection modes and pinning manipulations, prescribed motion | `sample_pin_spec`, `sample_manipulation`, `pin_mask`, `prescribed_pinned`, `prescribed_velocity` |
| `jobs.py` | 146 | growth table, job sampling, LPT assignment, body-mode scene specs | `growth_stage`, `sample_epoch_jobs`, `assign`, `sample_scene_spec` |
| `runner.py` | 657 | `JobRunner` for body mode, `SceneRunner` for v5 scenes with pre-roll, guards, refills, diagnostics | `make_runner`, `scene_batch`, `SceneRunner.start_epoch`, `load`, `commit`, `epoch_summary` |
| `bench/` | package | the evaluation benchmark of `docs/benchmark_design_20261008.md` (2026-10-09): held-out state set with float64 references of LIDO's own fixed point, tier A per-step accuracy, tier B rollouts, stratified cluster-bootstrap statistics, one scorecard page | `python -m experiments.lido.bench build-states / run / compare / report` |
| `osmo/` | scripts | the cluster side (2026-10-09): the OSMO job template `lido.yaml.j2`, `submit_wave.sh` (the first-fit wave), `fetch_reports.sh` (report branches to local run directories), `migrate_push.sh` (a local run's checkpoint to the assets branch); guide `osmo/README.md`; the dispatcher agent's files `docs/osmo_dispatcher_{brief,todo,status,inbox}.md` | `bash experiments/lido/osmo/submit_wave.sh` |
| `validation.py` | 397 | the loss, cheap and full-horizon validation, scene metrics, momentum drift | `local_objective`, `validate_cheap_v5`, `validate_full_horizon_v5`, `scene_metrics` |
| `report.py` | 664 | `report.json`, `progress.json`, `epochs.csv` writer with the dashboard's key set; headline CLI | `RunReport`, `build_epoch_record`, `summarize_cheap_validation`, `summarize_full_horizon`, `selection_better` |
| `config.py` | 260 | `TrainConfig`, the JSON key set; unknown keys rejected | `TrainConfig.load`, `from_dict`, `to_dict` |
| `train.py` | 481 | the trainer: DDP, schedule, step cap, ticks, validation, checkpoints, resume, warm start | `train`, `main`, `cosine_lr`, `step_cap`, `save_checkpoint`, `reset_readout_on_mode_switch` |
| `capture.py` | 151 | one query plus commit as a CUDA graph | `CapturedQuery`, `sync`, `replay` |
| `rollout.py` | 371 | stand-alone beam rollout, checkpoint loading with the trained step cap, inference compile | `load_network`, `checkpoint_step_cap`, `compile_inference`, `rollout`, `main` |
| `newton_solver.py` | 386 | `SolverLIDO`, a Newton `SolverBase` over hex bodies as particles | `add_hex_body`, `attach_bodies`, `SolverLIDO.step` |
| `render_scenes.py` | 756 | fixed demo sequences rendered to GIFs per epoch, index pages, publishing | `main`, `render_epoch`, `simulate`, `render_frames`, `load_step`, `publish` |
| `fem_accuracy.py` | 546 | the four clamped-beam correctness scenarios with timing | `main`, `run_scenario`, `compute_metrics`, `build_beam` |
| `fem_accuracy_vbd_residual.py` | 191 | hex residual evaluated at Newton VBD's positions | `main` |
| `fem_accuracy_plot.py` | 160 | residual-against-time plots | `main` |
| `fem_accuracy_site.py` | 1085 | the FEM accuracy web page with variant columns and timing tables; imports the old package's report module | `main`, `build_site` |
| `pd_baseline.py` | 792 | ADMM projective dynamics baseline on the same hex potential and beam tests | `main`, `ADMMSolver` |
| `pd_comparison.py` | 379 | markdown comparison of PD, LIDO and VBD on the beam tests | `main` |
| `pinning_gallery.py` | 1007 | VBD renders of every pin mode and manipulation; FEM test section | `main` |
| `diagnose_explosion.py` | 332 | per-body and per-cell instrumentation of a render sequence; L-BFGS reference | `main` |
| `bench_query.py` | 191 | per-query timing: eager, captured, compiled | `main` |
| `bench_multigrid.py` | 224 | multigrid benchmark against cuDSS and Kron | `main` |
| `compare_runs.py` | 76 | side-by-side epoch table of two run directories | `main` |

Tests: `experiments/lido/tests/`, 54 Python files, 535 test functions in 49 `test_*.py` modules, `unittest` style.
`tests/oracle.py` wraps the old package as a black box for the parity tests; `tests/reference/` holds the bitwise
pinned-beam reference and a recorded v5 scene. GPU tests are skipped without CUDA.

### 3.2 Data flow of one query

1. `Step.prepare(batch, sel, gens)`, `step.py:375`, at the start of a physical step: `Y = X + V + g`, pinned rows
   `Y = X`; the step-constant modes `m_Y`, `m_prev`, the damping anchor `C_prev`, the frame `R_ref`, the centroid
   constants `c_n`, `cdot_n`; the candidate `x = Y` or `Y + noise`; `pairs = contact.detect(X, V)`; one energy pass
   `E, gX = energy_and_grad(x)`; the Picard constant.
2. `Step.query(batch)`, `step.py:209`: modes and `F_c` of `x`; frames `R`; projected gradient
   `g_m = fusion.project_gradient(gX)`; features; `out = net(...)`; `dm = R (step corr)`; the centroid target `c_t`
   for free bodies, learned or Newton; `d = fusion.fuse(modes_to_gauss(dm), centroid_target=c_t)`; `cand = x + d`;
   `E_after, gX_after = energy_and_grad(cand)` with the graph kept to the network; `QueryOutput`.
3. `Step.commit(batch, out)`, `step.py:365`: `x <- cand`, `E <- E_after`, `gX <- gX_after`, history `<- (g_m, dm)`.
4. After `K` queries, `Step.advance(batch, sel, gens, prescribed, prescribed_velocity)`, `step.py:471`:
   `X_prev <- X`, `X <- x`, `V <- X - X_prev`, pinned rows to the prescribed values, then `prepare`.

### 3.3 Data flow of one training update

`train.train`, `train.py:144`: build `Net`, optionally `compile_layers(dynamic=True)` for v5; AdamW; load
`--init-from` weights through `adapt_state_dict` or `--resume` the full state; wrap in DDP; `Step(model,
Fusion(batched=True), aug, noise, **translation_options(cfg))`; `make_runner`. Per epoch: set the learning rate and
the step cap, `runner.start_epoch(epoch)` with the pre-roll of every queued scene, then per update:
`out = step.query(runner.batch)`; `loss = local_objective(...)` masked by `batch.active`; `backward`; clip; `opt.step`;
`runner.commit(out)` which advances or loads scenes and applies the guards; `report.log_update` every `log_every`.
Ticks every `tick_updates` run a small cheap validation on rank 0 with all ranks at a barrier. At the epoch end rank
0 validates, selects, writes `report.json`, `progress.json`, `epochs.csv` and the checkpoints.

### 3.4 Inference paths

- `rollout.rollout`, `rollout.py:158`: one beam, `load_network` restores the config and the trained step cap,
  `Step(pair_capacity=capture)`, optional `CapturedQuery` replayed `K` times per step, optional
  `compile_inference` with `torch.compile` mode `max-autotune-no-cudagraphs` on the layers, the edge encoder and
  the feature chains, `rollout.py:148`. Writes an npz.
- `render_scenes.simulate`, `render_scenes.py:272`: eager queries on v5 scenes, `QUERIES_PER_STEP 8`, no noise.
- `fem_accuracy.run_scenario`, `fem_accuracy.py:288`: the clamped beam on the Kron solve, driven far face through
  prescribed pins, capture and compile by default, `--deterministic` for bitwise runs.
- `newton_solver.SolverLIDO`, `newton_solver.py:163`: hex bodies as Newton particles, pinned corners are particles
  of zero inverse mass, the model's ground plane is the contact plane, one captured query per model.

## 4. How to run

All commands run from the worktree root with the worktree's `.venv`, Python 3.12, torch 2.11 CUDA 12.8. Set
`CUDA_VISIBLE_DEVICES` per job. Results go to a new dated directory under `generated/`.

### 4.1 Training, resume, warm start

Every campaign has a `generated/<run>/start.sh` that wraps the trainer. The v8 one, `generated/lido_v8_20261006/start.sh`:

    NPROC=3 CUDA_VISIBLE_DEVICES=0,1,2 bash generated/lido_v8_20261006/start.sh
    bash generated/lido_v8_20261006/start.sh --init-from generated/lido_v7_20261005/checkpoints/latest.pt
    bash generated/lido_v8_20261006/start.sh --resume generated/lido_v8_20261006/checkpoints/latest.pt

The script runs

    .venv/bin/python -m torch.distributed.run --nproc_per_node $NPROC --master_addr 127.0.0.1 --master_port 29539 \
        -m experiments.lido.train --config $RUN/config.json --run-dir $RUN [--resume ckpt | --init-from ckpt] [--max-updates N]

with `NCCL_P2P_DISABLE=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and a 10800 s collective timeout.
`train.py:8` documents the same `torchrun` form. The config is the `TrainConfig` JSON; unknown keys fail, `config.py:236`.
`--resume` restores weights, optimizer, counters, the selection record and the step-cap ramp state; a resume in the
same run directory keeps `report.json` history. `--init-from` takes weights only and adapts them across token width,
edge module and translation mode, `network.py:399`. A run that switches `translation_mode` resets the read-out to
zero, `train.py:116`. `generated/lido_v8_20261006/resume_retry.sh` wraps the resume in three retries.

Headline of a run: `.venv/bin/python -m experiments.lido.report generated/lido_v8_20261006`.
Two runs side by side: `python -m experiments.lido.compare_runs <reference_run> <candidate_run> --epochs 6`.

### 4.2 Rendering

    python -m experiments.lido.render_scenes --run generated/lido_v8_20261006 --now --publish-slug lido-v8-renders
    python -m experiments.lido.render_scenes --run <run> --watch --every 5 --publish-slug <slug>
    python -m experiments.lido.render_scenes --run <run> --epoch 16 --translation implicit_contact

Output goes to `<run>/renders/epoch_XXXX/` with GIFs, key frames, `stats.json`, `manifest.json`, and
`<run>/renders/index.html`. `--translation` overrides the free bodies' centroid update, `render_scenes.py:234`.
`--publish-slug` calls `~/.codex/skills/publish-artifact/scripts/publish_artifact.py`, `render_scenes.py:703`.

### 4.3 The FEM accuracy harness

    python -m experiments.lido.fem_accuracy --checkpoint <run>/checkpoints/epoch_0016.pt \
        --iterations 2 4 8 16 --out generated/fem_accuracy_<tag>_<date> --device cuda:3 [--deterministic] [--no-capture] [--no-compile]

Scenarios: extension, stretch, twist, compression_release, `fem_accuracy.py:113`. Output per `lido_K<K>/<scenario>/`:
`trajectory.npz`, `metrics.json`, `run.json`, `residuals.npz`, plus `summary.json`. Companions:

    python -m experiments.lido.fem_accuracy_vbd_residual --iterations 10 20 100 --out <res>/vbd_residual --device cuda:1
    python -m experiments.lido.fem_accuracy_plot --res <res> [--pd-res generated/pd_baseline_20261007] --out <dir>
    python -m experiments.lido.pd_baseline --iterations 1 2 4 8 16 32 64 --out generated/pd_baseline_<date> --device cuda:0
    python -m experiments.lido.pd_comparison --pd <pd> --lido <lido> --vbd <vbd> --vbd-residuals <res>/vbd_residual --out <file.md>

### 4.4 Site and publishing tools

    python -m experiments.lido.fem_accuracy_site --root <root> --variants-root <variants> --vbd-residuals <res>/vbd_residual \
        --timing <timing> --vbd-timing <vbd_timing.json> --out <root>/site
    CUDA_VISIBLE_DEVICES=3 python -m experiments.lido.pinning_gallery --publish-slug lido-pinning-modes-<date>

`fem_accuracy_site.py` imports `fem_accuracy_report` and `fem_accuracy_scenarios` from the old package
`experiments/learned_intrinsic_solver/`, `fem_accuracy_site.py:1010`. The training dashboard publisher also lives
in the old package, `publish_mixed_report.py` per `experiments/lido/docs/dashboard_keys.md`; the tmux session
`LIDO-v8-web` runs it. This overview did not read the old package.

Other tools: `bench_query --plane --profile`, `bench_multigrid --sizes all`,
`diagnose_explosion --run <run> --checkpoint epoch_XXXX.pt --sequence voxel_well_stiff --out diag.json`.

### 4.5 Tests

The tests use `unittest`; `pytest` is not installed in the venv. Verified forms:

    .venv/bin/python -m unittest discover -s experiments/lido/tests -t .            # the whole suite
    .venv/bin/python -m unittest experiments.lido.tests.test_step -v                 # one module
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -m unittest discover -s experiments/lido/tests -t . -p "test_hex.py"

GPU, nvmath and oracle tests skip when their resource is absent. The parity tests need the v4 checkpoint and the
old package. The spec's full-suite counts on 2026-10-02 were 249 and then 258 tests; the suite now holds 535
test functions. Before a commit run `uvx pre-commit run -a` as `AGENTS.md` asks.

## 5. Conventions and pitfalls for agents

- Never write into an existing `generated/lido_*` or `generated/training_*` directory. Results go to a new dated
  directory under `generated/`, for example `generated/fem_accuracy_<tag>_<YYYYMMDD>`.
- Commit only task files. Never commit `notes/*`, `CONTEXT.md` or `docs/adr`; they are the owner's records and
  show as untracked or modified in `git status` on purpose. Run `pre-commit` first. Commit and push as two separate
  commands.
- No method change without the owner's approval. The spec records every method decision with a date and the
  owner's name. Implementation changes must keep the method bitwise where a reference exists,
  `tests/reference/pinned_beam_reference.pt`.
- `physics.DETERMINISTIC` is opt-in and off by default, `physics.py:31`. It makes the object sums float64 cumulative
  sums and the corner gradient a fixed-order gather. `fem_accuracy --deterministic` sets it and switches the compile
  mode to `default`.
- cuDSS solves are not bitwise reproducible between calls, `physics.py:29`, `fem_accuracy.py:242`. The Kron solve
  is. The beam harness pins both faces as `z_faces` so the driven beam stays on the Kron solve.
- The step cap must come from the checkpoint at inference. `Net.step_cap` is a non-persistent buffer and
  `load_state_dict` leaves it at `max_step_size`. Use `rollout.load_network`, which calls
  `rollout.checkpoint_step_cap`, `rollout.py:82`. Checkpoints before 2026-10-07 carry no `step_cap` key; the loader
  falls back to the run's `report.json`, then to the ramp formula.
- The learned translation head cannot be CUDA-graph captured: the contact-cell gather has a data-dependent shape.
  `rollout --translation learned --capture` raises, `rollout.py:210`. `render_scenes` runs eager and is fine.
- `Batch.release()` before dropping a batch: cuDSS factors and Warp meshes live outside torch's allocator,
  `batch.py:261`. The v6 run leaked device memory without it.
- A `Fusion` instance caches factors per grid key and dtype with an LRU bound of 64; a batch caches its batched
  solver in `Batch.fusion_cache`, reset by `relayout`.
- The DDP contract: every parameter must receive a gradient on every update. Empty-contact and all-pinned batches
  are handled, `network.py:143`, `fusion.py:656`, `global_translation.py:211`. A new module needs the same care.
- The `Step` keeps `noise_prob 0.5` by default and the validation uses the same rule, `validation.py:65`.
- `TrainConfig.from_dict` rejects unknown keys; a new key needs a default in `config.py` and a config-round-trip test.
- The old prototype `experiments/learned_intrinsic_solver/` is read-only for LIDO work and only the parity oracle,
  the FEM site and the VBD residual tool import it.
- Long jobs run in tmux as `LIDO-<campaign>`, `LIDO-<campaign>-web`, `LIDO-<campaign>-renders`. Never touch a tmux
  session whose name contains `kanna`. One campaign per machine; keep one GPU free for tests, `notes/compute.md`.

## 6. Current state on 2026-10-08

### 6.1 Run v8, `generated/lido_v8_20261006`

Config highlights, `config.json`: v5 scene mode, 128000 cells per scene, 192 scenes per epoch, voxel bodies from
the 2048-shape library, `kappa` 10 to 1000, drift 0.1 to 1.0 m/s, well on, growth stage every epoch, pre-roll up to
900 steps at 4 queries, A02 edge network with `edge_encoder_layers 1` and `edge_update_hidden 96`, learned
translation in the default `absolute` mode with 8 slots and 2 layers, beams 10 %, `pinned_body_fraction 1/3`,
resting 0.3, pin modes 25/30/15/15/15 %, manipulations 50/20/10/10/10 %, learning rate 9.79e-5 with a cosine to
1e-6 over 30 epochs from epoch 13, `validation_full_scene_count 4`, ticks every 4000 updates, a checkpoint every 30
minutes. The parameter count in `report.json` is 1,998,994 including the translation head.

Launched fresh on 2026-10-06 on 4 ranks, resumed several times after crashes and a learning-rate change, the last
resume on 2026-10-07 19:35 UTC on 3 DDP ranks on L40 GPUs 0 to 2, `notes/compute.md`, `report.json` `world_size 3`.
The process received SIGTERM at 19:28 UTC on 2026-10-08 during epoch 17, `logs/train.log`. No training process runs
and the GPUs are idle. `progress.json` still says `running`; the web publisher shows `interrupted`. Completed: 16
epochs, 387,610 updates. Checkpoints `epoch_0001.pt` to `epoch_0016.pt`, `latest.pt`, `best_validation.pt`.

| Epoch | Stage | Step cap | Full-horizon metric, N | Eligible | Pre-roll share of wall time, rank 0 |
|---|---|---|---|---|---|
| 1 | 0 | 0.0050 | 1434 | yes | 0 |
| 2 | 1 | 0.0106 | 121 | yes | 0 |
| 3 | 2 | 0.0163 | 106 | yes | 0 |
| 4 | 3 | 0.0219 | 188 | yes | 0 |
| 5 | 4 | 0.0219 | 94 | yes | 0 |
| 6 | 5 | 0.0275 | 51 | yes | 0 |
| 7 | 5 | 0.0331 | 323 | yes | 34 % |
| 8 | 5 | 0.0331 | 95 | yes | 29 % |
| 9 | 5 | 0.0388 | 105 | yes | 49 % |
| 10 | 5 | 0.0388 | 44 | no | 38 % |
| 11 | 5 | 0.0444 | 36 | no | 43 % |
| 12 | 5 | 0.0500 | 96 | yes | 42 % |
| 13 | 5 | 0.0500 | 102 | yes | 33 % |
| 14 | 5 | 0.0500 | 1830 | yes | 49 % |
| 15 | 5 | 0.0500 | 84 | yes | 44 % |
| 16 | 5 | 0.0500 | 60 | yes | 46 % |

The best eligible selection is 51.0 N from epoch 6; `best_validation.pt` is the epoch-6 file. `report.json` labels
that record `epoch 12` because a resume re-stamps the record with the resume epoch, `train.py:237`; see section 7.

### 6.2 Next

The owner's statement: an ablation round is next. `notes/compute.md` names the planned jobs for the 2-GPU VM: a
loss ablation with the energy-increase penalty at 0, and a parallel campaign with the scaled translation mode from
scratch. `notes/ablation-list.md` is the older list of A01 to A05 and the global translation variants. The scaled
translation mode is implemented and tested, `tests/test_translation_mode.py`, and not yet trained: no run directory
uses `translation_mode scaled`.

### 6.3 Known open issues

- Resting bias of the learned translation in `absolute` mode. The head keeps a residual horizontal `t` of 0.0003 to
  0.003 cells per query on bodies resting on the floor (measured per epoch on 2026-10-08, 1 to 2 % of the cap); the fusion enforces it and the inertial target carries it
  over, so resting bodies slide, `step.py:187`. The diagnostic `translation_rest_bias_mean` and `_max` records it
  per epoch and in the validation, `physics.py:255`, `runner.py:556`; it is `None` in the v8 records because the
  diagnostic landed after the last resume. The `scaled` mode is the proposed fix: a body at rest has `dc = 0` and
  the head cannot move it. `render_scenes --translation implicit_contact` shows the floor behaviour without the head.
- Pre-roll cost. Every scene of the rank's queue is pre-rolled at the epoch start with the epoch-start weights,
  `runner.py:325`. On rank 0 this took 29 to 49 percent of the epoch wall time over epochs 7 to 16, see the table.
  Component profile of 2026-10-08: `experiments/lido/docs/profile_20261008.md` (one pre-roll query 80 ms on a
  128k-cell scene, 104 s per scene, 90 scenes per rank per epoch; one training update 150 ms, the edge chain 43 %
  of it). `pre_roll_exempt_manipulated` is off, so every scene pays it.
- Frozen pairs. The pair list is frozen per step; a translation larger than the detection margin can leave a sample
  without its partner, spec section 13. `stale_sample_fraction_mean` measures it; it reads about 1e-6 in v8.
- Epochs 10 and 11 lost a goal scene; epoch 14's metric jumped to 1830 N; both are visible in the table and not yet
  explained in the records I read.

## 7. Where the code and the documents disagree

- Pre-roll exemption. Spec section 14 says scenes with a hanging or manipulated body skip the pre-roll. The code
  default `pre_roll_exempt_manipulated False` pre-rolls every scene; the config comment dates the change to
  2026-10-06, `config.py:171`. The v8 config does not set the key, so v8 pre-rolled every scene from epoch 7.
- Parameter count. Spec section 14 gives 838,924 parameters for the v8 network. `report.json` reports 1,998,994;
  the difference is the `GlobalTranslation` head, which the spec figure does not count.
- Best-selection epoch after a resume. `train.py:237` calls `report.set_best_selection(best, start_epoch - 1)`,
  which overwrites the record's `epoch` with the resume epoch. The v8 report says epoch 12 for a metric reached at
  epoch 6. The checkpoint file is right; the label is not.
- Loss form. Spec section 1 and section 7.3 show the linear `relu` increase penalty. The code default is the
  bounded `asinh(relu(...))` since the v5 decisions, spec section 11, `config.py:66`. Both forms exist behind
  `bounded_increase`.
- Dashboard keys path. `report.py:7` cites `docs/dashboard_keys.md`; the file is `experiments/lido/docs/dashboard_keys.md`.
- Launch command. `train.py:8` shows `torchrun`; the campaign scripts use `python -m torch.distributed.run`. They
  are the same entry point.
- Rollout translation default. `Step.__init__` defaults to `implicit_contact`, `step.py:147`, and the module
  docstring calls it the default since 2026-10-01; spec section 10 first recorded `picard` as the default before
  that decision. The code follows the later decision.
- Spec section 1 lists `nu U[0.2, 0.49]`; the code default is `poissons_ratio_range (0.25, 0.49)` so that
  `lambda >= mu`, `config.py:76`. The spec records the change in section 12.

## 8. Changes since 2026-10-09

Open technical items live in `docs/TODO.md`, the project's one to-do list (2026-10-13).

All options keep the v8 behaviour by default unless noted; every existing config and checkpoint runs unchanged.

| Date (UTC) | Change | Where | Default and effect |
|---|---|---|---|
| 10-09 00:40 | `num_layers`: several identical attention layers; each layer refines the edge code and passes it on (`Layer.forward` returns `(x, e)`). `context_window`: the cell-graph window, "face" (7 edges per interior cell), "ring1" (27, the v8 graph), "ring2" (125). | `config.py`, `network.py`, `grid.py` (`NEIGHBOURHOODS`, `neighbourhood_offsets`, `cell_graph`, `GridCache(device, neighbourhood)`) | 1 layer, "ring1" (v8) |
| 10-09 02:00 | `continue_failed_jobs`: a failed scene is replaced by a spare pre-rolled scene instead of stalling the other processes; `spare_scene_count` spares per epoch | `runner.py`, `config.py` | off, 0 (the ablation configs set true, 16) |
| 10-09 02:00 | The evaluation benchmark package: held-out state set with float64 references of LIDO's own fixed point, tier A per-step accuracy, tier B rollouts, stratified cluster bootstrap, scorecard page | `bench/` (`python -m experiments.lido.bench build-states / run / compare / report`), design `docs/benchmark_design_20261008.md`, overview with pilot data `docs/benchmark_overview_20261009.md` and `benchmark_overview_figures.py` | not yet run on the ablation; section 11 of the overview lists ten open issues and the energy skip rule needs a decision |
| 10-09 23:59 | `contact_fusion`: how the pooled collision vector (17 numbers per cell) joins the node features. "concat" appends it before the node encoder; "add" projects it to the width and adds it to the node encoder's output | `config.py`, `network.py` (`CONTACT_FUSIONS`, `Net.contact_projection`), tests `test_contact_fusion.py` | "concat" (v8) |
| 10-10 06:30 | `gradient_input`: the network's physical input gradient. "fusion": the corner gradients projected through the fusion matrix; "local": projected onto the local modes (2 x P_modes), no projection solve. On float32 CUDA both now take the analytic Warp forces instead of autograd; the contact kernel accepts compact training pairs; the trainer refuses to resume a checkpoint under the other scheme. Cherry-picked from Anka's fusion branch `lido-vector-unet` (commit eb75977db). | `config.py`, `network.py`, `step.py`, `physics.py`, `contact.py`, `contact_kernel.py`, `energy_kernel.py`, `train.py`, tests `test_gradient_input.py` | "fusion"; a checkpoint without the key is "fusion". Rule (`configs/README.md`): every new config sets "local"; the 2026-10-09 ablation keeps "fusion" |
| 10-10 09:23 | `grid_cache_grids`: `GridCache` keeps at most this many grids and drops the least recently used. Before, every voxel body's grid stayed on the GPU for the whole run (about 29 MB per 32k-cell grid; 3 GB per epoch on a 1-GPU run), which crashed `heads12`, `scaled` and `edge48` after 16 to 19 epochs. A live batch keeps its own grid, so eviction is safe. | `grid.py` (`DEFAULT_MAX_GRIDS`), `config.py`, `train.py`, test in `test_context_layers.py` | 256. Jobs started before 09:23 UTC on 2026-10-10 run the old code |
| 10-09 to 10-10 | The ablation campaign: 16 arms at seed 73 in the 24-hour regime (32k cells, 96 scenes per epoch, cosine 1.4e-4 to 1e-6), first wave 20 epochs (complete 2026-10-10 19:26 UTC), second wave 60 epochs (configs `ablation_60ep/`, job tag `60ep`, running). The arm without the learned translation module is `no_head` in wave 1 and `no_translation` in wave 2. | plan `docs/ablation_plan_20261009.md` (with every option tested before the ablation), results `docs/ablation_results_20261010.md`, configs `configs/ablation_8gpu/`, `ablation_60ep/`, `ablation_24h/` | first-wave reading: no architecture choice separates from base; the learned translation module is needed (without it only 56 % of validation rollouts survive); the scaled mode is unstable; a second layer helps a little |
| 10-09 | Campaign board: `campaign_board.py --runs-dir <dir> --runs-label OSMO` adds a row for every fetched cluster run | `campaign_board.py`, tests `test_campaign_board.py` | page https://ankachen.com/artifacts/lido-ablation-20261009/index.html |
| 10-10 03:57 | Benchmark CLI: `--set-version` defaults to the harvest's own version (the literal "v1" had mislabelled v2 sets) | `bench/cli.py` | |
| 10-12 23:50 | Reference-free benchmark mode: `build-states --no-reference` (no exact answer; the force residual in N and the energy change per state), tier A `evaluate_reference_free`, tier B guards `magnification` and `residual`, tier B ranked by survivors then residual mean; tier A and tier B are summarised separately. Loss ablation switches: `loss_form` (energy, change), `loss_scale` (before, floor), `loss_floor_scale`, `loss_body_weight` (mean, cells); config set `configs/ablation_loss` (9 arms x seeds 73, 75, 76, 60 epochs, `gradient_input` local). | `bench/`, `validation.local_objective`, `validation.body_loss_weights`, `config.py`, `train.py` | Defaults unchanged: the current loss. The 2026-10-12 state set `generated/benchmark_20261012` scores the 64 ablation checkpoints on the development VM. |
| 10-13 15:30 | `translation_cells`: which cells the learned translation reads. "contact" (v7 to v8, every checkpoint so far: the cells holding a contact token, a data-dependent set) or "all" (every cell of the batch, static shape). Anka, 2026-10-13: the body's translation depends on its whole inertia and stiffness, not only on the contact; the v7 choice of the contact cells alone was the agents' design and was never put to her. "all" is the default; the configs of every earlier run carry "contact" explicitly and `rollout.load_network` fills it in for an older saved checkpoint. Cost at 128k cells: 15.6 instead of 4.2 ms per query; equal below 32k. | `config.py`, `global_translation.all_cells`, `step.learned_centroid_target`, `step.translation_options`, `rollout.load_network` | Existing configs and checkpoints behave as before through the explicit "contact". |
| 10-13 22:00 | `correction_direction`: "squash" (v1 to v8: `raw / sqrt(1 + |raw|^2)`, a bounded 21-vector whose norm still carries magnitude, times the per-cell step) or "unit" (length 1 per cell, the magnitude in the step head alone; the step head starts at sigmoid(-5.3) of the cap). Anka, 2026-10-13: LeCO normalises its direction and keeps one adaptive scale per body; option 1 tests the per-cell normalisation as the arm `L2combo_unitdir`. | `config.py`, `network.Net.correction`, `network.from_config` | Default "squash": existing configs and checkpoints behave as before. |
| 10-13 23:00 | `correction_direction` "body_rms": LeCO's output form. The squashed field is normalised by its RMS over the body's cells; one log step length per body, reset to `scale_init_fraction` x cap at the step start, changed per query by a pooled tanh controller (`scale_growth_rate`, `scale_shrink_rate`) and clamped to [`scale_min_fraction` x cap, cap]; the per-cell step head is unused. Arm `L2combo_lecoscale`. | `network.body_rms_normalise`, `network.Net.scale_update`, `step.query`/`commit`/`prepare` (`batch.log_scale`) | Default "squash" unchanged. |
| 10-15 06:30 | `global_norm_source` "query_slots" (Anka): k learned query slots attend over the body's cell embeddings and the norm head reads their outputs; query pooling for the body norm without the translation module. Arm `L2combo_globalnorm_query_slots`. | `network.Net` (`global_norm_query_slot_vectors`, `global_norm_query_kv`, `norm_head`), `config.TrainConfig.global_norm_query_slots` | Default "pooled" unchanged. |
| 10-14 22:40 | The capless forms are the defaults (Anka): `TrainConfig` `correction_direction` "cell_norm", `translation_mode` "lognorm". All 95 older configs carry "squash" / "absolute" explicitly; `rollout.load_network` fills them into a saved checkpoint config without the keys; the trainer refuses to resume a checkpoint under another form or mode. | `config.TrainConfig`, `rollout.load_network`, `train.train` (resume guard), `configs/**/*.json` | The capped forms stay available for the running arms (TODO 9). |
| 10-14 22:30 | `correction_direction` "cell_norm" (Anka): the "unit" direction per cell with a per-cell length exp(step head), no cap and no sigmoid; the step head's bias starts at log(`cell_norm_start`) = log(0.005 cells). The per-cell counterpart of "global_norm". Arm `L2combo_cell_norm`. | `network.Net` (`cell_norm_start`, `_forward`, `correction`), `config.TrainConfig.cell_norm_start` | Default "squash" unchanged. |
| 10-14 18:30 | `contact_pooling` "query_slots" (Anka): the contact encoder pools a cell's tokens with k learned slot queries (`contact_query_slots`, 4 or 8) that attend to the cell's tokens after the token self-attention, instead of the mean and the max; the k outputs go through the same zero-initialised projection to the 16 contact channels. Arms `L2combo_contact_query_slots4`, `L2combo_contact_query_slots8`. | `network.ContactEncoder` (`query_slot_vectors`, `query_slot_norm`, `query_slot_kv`), `network.query_slot_attention_pool`, `network.CONTACT_POOLINGS` | Default "meanmax" unchanged. |
| 10-14 06:30 | `correction_direction` "global_norm" replaced "body_rms" (Anka: no hacks, no caps). The raw field is normalised to RMS 1 over the body's cells; ONE norm per body, exp of a linear head on the body's mean embedding (bias log(`global_norm_start`) = log(0.005 cells), weights 0), no state and no upper bound. `translation_mode` "lognorm": the read-out emits a direction and a log length, t = exp(raw[3]) x unit direction, no cap. `Step.commit` rejects a query whose energy is not finite for an object (the object keeps its state; `batch.rejected` counts it). The body_rms code, its five constants and the lecoscale configs are deleted. Arms `L2combo_globalnorm` and `L2combo_globalnorm_trans` (`global_norm_source` "translation": the norm is one more column of the translation module's read-out, `GlobalTranslation(norm_column=True)`; `Step.query` runs the translation module first and `learned_centroid_target` fills `out.log_norm`). | `network.Net` (`norm_head`, `global_norm_source`), `network.body_rms_normalise`, `step.query`, `step.commit`, `step.learned_centroid_target`, `global_translation.GlobalTranslation` (`READOUT_WIDTHS["lognorm"]`, `norm_column`), `batch.rejected`, `capture.STATE` | Defaults "squash", "absolute" and "pooled" unchanged; the step caps stay for the capped forms until their arms are benchmarked (TODO 9). |
| 10-13 23:30 | The default training path is the constant rate with cooldown copies: `TrainConfig` defaults `lr_schedule` "constant", `max_epochs` 400, `checkpoint_interval` 20, `cooldown_epochs` 5; `cooldown_from_epoch` N makes a run the cooldown copy of another run's epoch-N checkpoint (`train.schedule_lr`, `train.effective_config`); the template pushes every epoch checkpoint by default (`keep_epochs` "all"); `combo_followups.sh` passes one override. | `config.py`, `train.py`, `osmo/lido.yaml.j2`, `osmo/combo_followups.sh` | Older configs carry their schedule keys explicitly and behave as before; cosine stays as `lr_schedule` "cosine". |

Corrections to earlier sections: 2.2 describes one layer and the 27-cell window, which are now options; 3.1's module
table has new rows for `bench/`, `osmo/` and `campaign_board.py`; 6.2 and 6.3 are superseded by the ablation plan and
results documents.

## 9. Using the OSMO cluster and its dispatcher

OSMO is NVIDIA's batch system. One job is one container on a GPU node of a pool; for this project one job is one
training run of one arm at one seed, or one benchmark job. The nodes have no shared file system, so everything a run
produces comes back through branches of the private repository (`https://github.com/AnkaChan/newton-lido.git`).

Nobody on the development VMs can call the `osmo` client. An agent called the dispatcher runs on Anka's on-premises
instance inside the NVIDIA network. It reads its orders, submits the jobs, checks them every 15 minutes, resubmits a
failed job as a resume of its last pushed checkpoint, and records every job id, state and pool usage in
`docs/osmo_dispatcher_status.md`. Its standing brief is `docs/osmo_dispatcher_brief.md`.

How an agent on this machine gets a job started:

1. Put the config on the branch `ankac/learned-instrinic-solver` first (`configs/<set>/<arm>_s<seed>.json`); the job
   clones that branch.
2. Write an order into the dispatcher's inbox and push it:
   `bash experiments/lido/osmo/order.sh "<title>" "<plain words and the exact osmo submit command>" --push`.
   The command is
   `osmo workflow submit experiments/lido/osmo/lido.yaml.j2 --pool <pool> --set arm=<arm> seed=<seed> platform=ovx-l40 num_gpu=<g> num_cpu=<8g> memory=<32g> [config_set=<set>] [tag=<tag>] [migrate=1] [job=bench]`;
   `osmo/README.md` section 9 explains each piece (8 cores and 32 GiB per GPU; the dispatcher fills `<pool>` with
   the pool of that platform that has the most free GPUs; `tag` keeps a repeat of an arm on its own report branch;
   `migrate=1` resumes a run whose files `osmo/migrate_push.sh` put on the `assets` branch).
3. The dispatcher runs the command at its next pass and writes the job id into the status file.

How results come back: the job pushes `progress.json`, `report.json`, `epochs.csv`, `config.json` and the last 200
log lines every 15 minutes to the branch `osmo/<arm>_s<seed>[-<tag>][-migrated]`, and `latest.pt` plus
`best_validation.pt` with its final push (also after a crash). `bash experiments/lido/osmo/fetch_reports.sh <out-dir> [--checkpoints]`
copies every report branch into `<out-dir>/<run>/`; the campaign board shows them.

Files: `osmo/lido.yaml.j2` (the job template), `osmo/submit_wave.sh` (prints or runs a whole wave; environment
variables select the config set, tag, order and GPU counts), `osmo/fetch_reports.sh`, `osmo/migrate_push.sh`,
`osmo/order.sh`, `osmo/README.md` (the guide), `docs/osmo_dispatcher_{brief,todo,status,inbox}.md`.

## 10. The evaluation benchmark (`bench/`)

The benchmark is the final judgement of a trained network; it runs after training, not during it (Anka,
2026-10-08). Design: `docs/benchmark_design_20261008.md`. Overview with pilot data and figures:
`docs/benchmark_overview_20261009.md` and https://ankachen.com/artifacts/lido-benchmark-overview-20261009/index.html.

**Reference-free mode (Anka, 2026-10-12), the mode in use.** No exact answer: the step-to-step error of two
trajectories grows exponentially, so a ground truth cannot compare them. Two measures instead: the force residual
in newtons after K queries on shared states (and the residual ratio to the start, whose class-mean log10 is the
headline `S`), and the energy removed as a fraction of the start energy; along each network's own rollouts the
per-step residual and energy change, with the failure criteria magnification (edge ratio above 10), residual
(above 1e6 N) and NaN; penetration is reported. Built with `build-states --no-reference`; tier A and tier B are
summarised separately. The first results, the 60-epoch ablation arms: `docs/ablation_results_20261010.md`,
section "The benchmark of 2026-10-12", page https://ankachen.com/artifacts/lido-benchmark-20261012/index.html.
Benchmark jobs run on OSMO (`osmo/README.md` sections 10 and 11). The reference mode below stays available.

**What it measures.** How close one physical step gets to the exact answer. The exact answer of a state is LIDO's
own fixed point: the point where the float64 gradient of the frozen-load energy vanishes on the tangent space of the
active contact pairs, with the friction load lagged as the float32 code computes it (decision 3). It is not the
plain minimiser of `physics.energy`, which jumps at contact distance zero.

**The state set** (`bench/scene_sets.py`, `bench/states.py`): 32 held-out scenes from seed 20261008 (the trainer
uses seed 73), in three size classes, 8k, 32k and 128k cells (12, 12 and 8 scenes), and three regimes, training,
collision and pinned. Each scene is rolled by one of two driver checkpoints; the step starts at steps 0, 5, 20, 60,
150 and 299 are captured, 192 slots, with two spare steps per slot. A captured state is kept only when the step has
something left to solve:

| Rule | Threshold | Meaning |
|---|---|---|
| position rule | RMS of the start candidate's distance to the answer below 1e-3 cells | the start already sits on the answer |
| energy rule | energy left to remove below 100 times the largest body's loss floor | nothing to remove |

A state is also excluded when its reference is not trusted (`reference_b`, or two starts disagree). The pilot of
2026-10-09 showed the energy rule skipping 16 of 18 settled 8k states that passed the position rule; the threshold
is an open decision for Anka.

**The reference solver** (`bench/reference.py`) works in float64 on an exact twin of the float32 batch: load rounds
with Anderson mixing, stage A L-BFGS, stage B active-set Newton with PCG and a cuDSS factor as preconditioner.
Tolerances: projected residual 1e-8 relative, working set stable for 2 iterations, load change below 1e-6 (1e-4
accepted after 30 rounds, status `converged_loose`). One reference costs 1 to 30 minutes of one GPU.

**Tier A, per-step accuracy** (`bench/tier_states.py`): from every state, 8 queries in float64, deterministic.
Headline: the position ratio `rho_K` = RMS error after K queries over RMS error before, clipped to [floor, 10];
co-headline: the unsolved energy fraction; secondary: residual ratio, regression and wall-crossing flags. A ratio
of 0.1 means one digit of the error removed. Two passes: cleared history (headline, fair to every network) and
driver history.

**Tier B, rollouts** (`bench/tier_rollout.py`): the 32 scenes rolled 300 steps with the run's own translation;
survival (finite energy, no blow-up, penetration below the reset radius), residual, penetration, inverted cells.

**Statistics** (`bench/stats.py`): per state `log10 rho_8`; per size class the mean, then the mean of the three
classes; the page shows the geometric mean ratio. Confidence intervals: stratified cluster bootstrap over scenes
(the states of one scene are correlated), 10,000 draws, BCa at 95 %. Pairs of checkpoints: paired difference with
its interval, win rate, exact sign test over the 32 scenes, Holm correction against the leader. The repeatability
floor `R` is the spread of three repeats of the first checkpoint; a difference below `R` is a tie.

**Ranking** (`stats.rank_checkpoints`): eligible when every rollout survived with penetration below the reset
radius; among eligible checkpoints ascending headline; tied with the leader when the interval contains 0 or the
difference is below `R`.

**How to run** (`python -m experiments.lido.bench <subcommand>`): `build-states --scenes ... --config <run config>
--drivers <ckpt> <ckpt>` harvests and solves the references into a set directory; `run --set <dir> --checkpoints
...` scores checkpoints, then `compare` and `report` build `benchmark.json` and `index.html`. 82 CPU tests
(`tests/test_bench_*.py`). The full set costs about 70 to 100 GPU-hours of references; the plan is one 8-GPU OSMO
job (`job=bench`), then scoring the 16 pairs of first-wave checkpoints (final and best, collected under
`generated/ablation_20261009/checkpoints/`).

**Status 2026-10-10.** Pilot done (3 scenes at 8k, 48 references, 2 states kept). Not yet run on the ablation. Open
before the full build: the energy rule, and the ten code issues of the overview's section 11 (a silent build
failure on a twin-check error, `stalled` references below the tolerance, the two-start check, a false driver-split
warning, penetration measured at two moments, and smaller ones).
