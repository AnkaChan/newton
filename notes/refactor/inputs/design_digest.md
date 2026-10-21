# NIO design digest: the forward step, the training framework and every component (2026-10-20)

- Purpose: an overview of the current design and implementation of NIO (the code still calls it LIDO), in a summary then breakdown format, as asked in `notes/instructions/design-digest.md`. It is written to be read before the refactor of the collision handling, so the contact parts are marked and the elastic parts are shown in full.
- Code: worktree `/home/horde/Code/Graphics/newton-working-copies/learned-instrinic-solver`, branch `ankac/learned-instrinic-solver`, HEAD `bb613eab3` (2026-10-20), package `experiments/lido/`. Every code block is copied from that tree; `file:line` points at it.
- Sources besides the code: `experiments/lido/OVERVIEW.md` (2026-10-08, updated 2026-10-10), the derivation note `notes/fusion-integrator-derivation.md` (equation numbers below refer to it), the design spec `docs/superpowers/specs/2026-09-30-lido-rewrite-design.md`, and the profile `experiments/lido/docs/profile_20261008.md`.
- Timing: all milliseconds come from that profile, measured on 2026-10-08 at commit `8e982a5a` with the v8 weights on one L40. Code has changed since in two places that matter for the numbers: the contact energy of the training path now runs in the Warp kernel (it was the torch path when measured), and the layer count and the context window are options now. The shares are still the best record there is; nothing here was re-measured.
- Units: inside the solver every body is in normalised units, cell size $h = 1$, time step $\Delta t = 1$, one reference shear modulus $\mu_{\mathrm{norm}} = 1$. Positions are in cells, velocities in cells per step, energies in $\mu_{\mathrm{norm}} h^3$.
- Terms: a **cell** is one hexahedral element, a **corner** a shared mesh vertex, a **physical step** one implicit Euler step, an **iteration** (the code says *query*) one network call plus one fusion solve inside a step, the **candidate** $x$ the current guess of the end-of-step positions, a **free body** a body without pinned corners.

## 1. Introduction

NIO simulates hexahedral finite-element solids with contact by implicit Euler. One physical step is the minimisation of the incremental potential

$$ \Phi_n(x) = \frac{1}{2\Delta t^2}(x - y_n)^{\top} M (x - y_n) + E(x; x_n), \qquad y_n = x_n + \Delta t\, v_n + \Delta t^2 g \tag{2.1, 2.2} $$

where $E$ is the elastic plus damping plus contact energy and $M$ the lumped mass. A stationary point of $\Phi_n$ is a backward Euler step (derivation Proposition 2.1). A classical solver runs Newton or gradient iterations on $\Phi_n$. NIO replaces that inner loop by a learned iteration: $K$ iterations per step, each one a network proposal plus one linear solve.

The proposal is local. The network sees every cell in its own frozen rotation frame and proposes an increment of the cell's 21 deformation modes: three axis vectors and four warping vectors, no translation. Per-cell proposals do not agree at shared corners, so one weighted least-squares solve, the **fusion**, finds the single corner displacement that fits all per-Gauss-point target increments. The fusion matrix is constant per grid shape and factors as $I_3 \otimes K_s$, so one scalar solve serves all three coordinates. The gradient the network receives is the gradient of $\Phi_n$ projected through the same fusion, which is zero exactly where the true gradient is zero (derivation Proposition 5.1), so the fusion adds no spurious fixed points.

Training needs no ground truth. The loss is the incremental potential itself, evaluated on the fused candidate, with autograd through the fusion solve. One iteration is one training update; candidates and history are carried detached from iteration to iteration. Training data are random bodies, materials, poses and contact scenes drawn from seeds; no reference solver runs.

The solver today: one to three graph transformer layers of width 192 with 6 heads over cell tokens; contact enters as per-pair tokens pooled per cell; free bodies get their rigid translation from a separate target (a Newton step on the centroid, or a learned read-out). Training runs on scenes of about 300 voxel bodies and 128k cells in a walled world with a ground plane. Inference replays one CUDA graph per iteration.

## 2. The framework in pseudo code

### 2.1 One physical step at inference

```text
prepare(batch, sel)                                  step.py:552   start of a physical step
  Y      = X + V + g                                 step.py:560   inertial prediction (dt = 1); pinned rows: Y = X
  m_Y    = modes(Y);  m_prev, F_prev = modes_and_center(X)         step constants (modes are [C,7,3])
  C_prev = F_prev^T F_prev at the 8 Gauss points     step.py:566   damping anchor
  R_ref  = reference_rotation(X)                     step.py:567   body frame for the frame tie-break
  c_n, cdot_n = centroid(X), centroid(V)             step.py:568   free-body constants (eq. 7.11)
  x      = Y   (training: Y + multiscale noise with probability 0.5)   step.py:570-593
  pairs  = contact.detect(X, V)                      step.py:595   CONTACT: frozen pair list for the K iterations
  E, gX  = energy_and_grad(x)                        step.py:596   one energy pass; gX is the corner gradient [N,3]

for k in 1..K:                                       rollout.py:246  K = 8 in the benchmark
  out = query(batch)                                 step.py:239
    m_c, F_c = modes_and_center(x)                   step.py:244   21 modes and the centre deformation gradient
    R        = frames(F_c, R_ref)                    step.py:245   Warp: closest rotation per cell, detached
    g_m      = fusion.project_gradient(gX)           step.py:252   Gamma^T W B K_ff^-1 gX   ("local": 2 P_modes gX)
    feats    = features(x, R, m_c, F_c, g_m)         step.py:253   node [C,142], edge [E,24], cond [O,7], tokens [Q,23]
    net_out  = net(feats, edges, edge_offsets)       step.py:254   corr [C,7,3] in the cell frame, step [C]
    dm_world = R (step * corr)                       step.py:268   world-axis mode increment
    c_t      = centroid target of the free bodies    step.py:270-275  Newton step on the centroid, or the learned head
    d        = fusion.fuse(Gamma dm_world, c_t)      step.py:277   one solve: corner displacement [N,3]
    cand     = x + d                                 step.py:278
    E+, gX+  = energy_and_grad(cand)                 step.py:330   the energy pass of the next iteration
  commit(batch, out)                                 step.py:516   x <- cand, E <- E+, gX <- gX+, history <- (g_m, dm)

advance(batch, sel)                                  step.py:648   after K iterations
  X_prev <- X;  X <- x;  V <- X - X_prev             step.py:658-660  pinned rows take the prescribed values
  prepare(batch, sel)                                step.py:669
```

The CUDA-graph path (`capture.CapturedQuery`, `capture.py:86`) records `query` plus `commit` once and replays it $K$ times per step; `prepare` and `advance` run eagerly and `sync()` copies the rebound tensors into the graph's static buffers. The pair list is then in the capacity layout: a fixed number of rows per sample with a `valid` mask (`contact.detect(capacity=True)`).

### 2.2 One training update and one epoch

```text
train(cfg)                                           train.py:168
  net   = Net.from_config(cfg); net.compile_layers(dynamic=True)      the cell-graph layers through inductor
  opt   = AdamW(lr, weight_decay 1e-6)
  step  = Step(net, Fusion(batched=True), Augmenter, noise_prob 0.5, noise_range (0.01, 0.10), translation options)
  runner = SceneRunner(cfg, step, ...)               runner.py:235   one scene per rank at a time
  for epoch in 1..max_epochs:
    lr  = schedule_lr(epoch); net.step_cap = step_cap(cfg, advanced)   train.py:291 (cap formula below)
    runner.start_epoch(epoch)                        runner.py:324
      jobs = sample_epoch_jobs(seed, epoch): one Job(seed, K, H) per scene, H ~ U{1..H_max}, K a power of two
      queue = LPT assignment of the jobs by K*H to this rank
      pre-roll every queued scene: n ~ U{0..pre_roll_max_steps} inference steps with the epoch-start weights,
        settled (X, V, X_prev) kept on the host                          runner.py:351
      load(): realise the first scene, restore its settled state, prepare()
    for update in range(runner.U):                   runner.U = this rank's sum of K*H
      out      = step.query(runner.batch)            train.py:344   forward: one iteration with the graph kept
      loss_vec = local_objective(out.E_after, out.E_before, floor)      train.py:345  per body
      loss     = weighted mean over the finite, active bodies
      loss.backward(); clip_grad_norm 1.0; opt.step() unless the norm is not finite   train.py:360-363
      runner.commit(out)                             train.py:374
        step.commit(batch, out)                      x <- cand (detached), history
        guard: non-finite or exploded energy, or penetration > 3 r  -> fail the scene, load the next   runner.py:620
        k += 1; if k == K: advance() (new physical step: V, Y, candidate, pairs, energy pass); h += 1
        if h == H: load the next scene
    epoch end, rank 0: cheap validation (one step, K iterations) and full-horizon validation (K = 8, H = H_max)
      selection = mean final free-corner force residual, eligible only when every scene survived
      step cap advances one epoch only if the selection metric did not get worse    train.py:425-429
      checkpoints latest.pt, epoch_XXXX.pt, best_validation.pt; report.json, progress.json, epochs.csv
```

Candidate noise (`Step._perturb_batched`, `step.py:600`): with probability 0.5 the start candidate of a step is $Y$ plus a multiscale random field of RMS $U(0.01, 0.10)$ cells; a free body's field loses its mass-weighted mean so the inertial centroid is kept. Every parameter must receive a gradient on every update (DDP), which the empty-contact and all-pinned paths handle explicitly.

### 2.3 The data structures behind each module

Every batch is flat and sorted: objects are contiguous, edges are sorted by destination cell, contact pairs are sorted by owning cell, so every grouping is a CSR offsets vector (`structs.py:6`).

| Structure | Where | Main fields (shape) | Who writes it | Who reads it |
| --- | --- | --- | --- | --- |
| `HexConstants` | `hex.py:120` | `Gq` [8,8,3] shape-function gradients at the Gauss points, `weights` [8], `P_modes` [7,8], `Gamma` [8,9,21], `face_corners` [6,4], `face_normals` [6,3] | once per device | modes, energy kernels, fusion, contact |
| `Grid` | `grid.py:116` | `rest` [P,3], `cells` [C,8], `free`, `pinned`, `pinned_mask` [P], `edges` [2,E] sorted by dst with self edges, `edge_offsets` [C+1], `edge_rest` [E,3], `exposed` [C,6], `fixed_flags` [C,8], `mass` [P], `samples` (exposed face centres: cell, face, 4 corners), `ref_corners` [3], `neighbourhood` | `Grid.build` (box) or `Grid.from_voxels`, cached in `GridCache` | `Batch`, fusion factors, augmenter |
| `Batch` | `batch.py:61` | layout: `corner_off`, `cell_off`, `sample_off` [O+1], `cells` [C,8], `edges` [2,E], `edge_offsets` [C+1], `corner_obj` [N], `cell_obj` [C], `pinned` [N], `mass` [N], `flags` [C,14], `edge_rest`, `sample_*` [S], `free_objects` [O], `groups`; state: `X`, `V`, `X_prev`, `Y`, `x`, `gX` [N,3], `E` [O], `hist_grad`, `hist_update` [C,7,3], `hist_valid`, `active`, `rejected` [O]; step constants: `m_Y`, `m_prev` [C,7,3], `C_prev` [C,8,3,3], `R_ref` [O,3,3], `c_n`, `cdot_n` [O,3]; contact: `pairs`, `pair_layout`, `body_contact`, `meshes`, `static_mesh`; caches | `Batch.build`, `_layout`, `Step`, scenes | everything |
| `Material` | `structs.py:36` | per object: `lam`, `rho`, `eta`, `g` [O,3], `ke`, `kd`, `mu_f`, `kappa`, `beta`, `friction_eps`, `floor`, `mu_scale`, `mu_norm`, plus the SI record | `units.material_from_si` | energy, contact, conditioning, loss |
| `ContactScene` | `structs.py:119` | `plane_n` [O,3], `plane_d` [O], `plane_present` [O], static `points`, `normals`, `radii` with `point_offsets` [O+1], static `faces` [F,4,3] | scene generator | contact detection and tokens |
| `Pairs` | `structs.py:144` | Q rows: `token_offsets` [C+1] CSR by owning cell, `sample`, `cell`, `obj` [Q], `partner_point`, `partner_normal`, `anchor` [Q,3], `kind`, `radius`, `valid`, `partner_body`, `partner_face` [Q]; capacity layout: `padded`, `attn_pairs`, `attn_offsets`; `overflow` [S] | `contact.detect` once per step | contact energy, tokens, stiffness, translation targets |
| `Features` | `structs.py:204` | `node` [C,142], `edge_attr` [E,24], `cond` [O,7], `tokens` [Q,23], `token_offsets` [C+1], capacity-mode `token_valid`, `token_cell`, `token_attn`, `edge_sender` [E,21] | `features.features` | `Net.forward` |
| `NetOutput` | `structs.py:219` | `corr` [C,7,3], `step` [C], `hidden` [C,W], `log_norm` [O] | `Net._forward` | `Step.query`, translation head |
| `QueryOutput` | `structs.py:186` | `E_before`, `E_after` [O], `gX_after` [N,3], `cand_after` [N,3] with the graph, `dm_world`, `g_world` [C,7,3], `residual`, `inverted`, `step`, `picard_constant`, `proposed_modes`, `centroid_target` | `Step.query` | loss, `Step.commit`, runner |
| `Job`, `TrainConfig` | `structs.py:20`, `config.py:21` | `Job(seed, K, H)`; the full JSON key set of a run (network, regime, optimiser, scenes, contact, validation) | `jobs.sample_epoch_jobs`, `TrainConfig.load` | runner, trainer |

## 3. Component breakdown

Each component below gives: what it computes, the equations, the code that does it, the data it touches, whether it runs in torch or Warp, and its measured cost. The cost columns are: **T** = GPU ms per training update on the 128k-cell scene (149.5 ms total), **I** = GPU ms per inference iteration on the same scene (60.1 ms), **B** = GPU kernel ms per iteration on the 4k-cell beam (1.02 ms attributed, 1.13 ms replay).

### 3.1 Units and the material record (`units.py`, `structs.Material`)

One object's SI material becomes dimensionless groups; the energy of object $o$ is in $\mu_{\mathrm{norm}} h^3$:

$$ \mathrm{lam} = \frac{\lambda}{\mu},\quad \mathrm{rho} = \frac{\rho h^2}{\mu \Delta t^2},\quad \mathrm{eta} = \frac{\eta}{\mu \Delta t},\quad g' = \frac{g\,\Delta t^2}{h},\quad k_e' = \frac{\kappa E h}{\mu_{\mathrm{norm}} h},\quad k_d' = \frac{\beta k_e \Delta t}{\mu_{\mathrm{norm}} h \Delta t},\quad \varepsilon_f' = \frac{\varepsilon_f \Delta t}{h},\quad \mathrm{mu\_scale} = \frac{\mu}{\mu_{\mathrm{norm}}} $$

In body mode $\mu_{\mathrm{norm}}$ is the body's own $\mu$. In a scene it is the geometric mean of the bodies' shear moduli (`reference_modulus`, `units.py:114`), so that the energies of bodies in contact add up in one unit.

```python
# units.py:93-111
return Material(
    lam=t(lam / mu),
    rho=t(rho * h**2 / (mu * dt**2)),
    eta=t(eta / (mu * dt)),
    g=torch.tensor([[gi * dt**2 / h for gi in g]], dtype=dtype, device=device),
    ke=t(ke / (mu_n * h)),
    kd=t(kd / (mu_n * h * dt)),
    mu_f=t(mu_f),
    kappa=t(kappa),
    beta=t(beta),
    friction_eps=t(friction_epsilon * dt / h),
    floor=t(floor_si / scale),
    ...
    mu_scale=t(mu / mu_n),
    mu_norm=t(mu_n),
)
```

The loss floor (`units.py:61-68`) is the float32 round-off level of the body's energy, or at least the work of lifting the body by one cell, $\rho V \lvert g\rvert h$. The 7 FiLM conditioning channels are `log1p lam, log rho, log1p |g|, log1p eta, log1p kappa, beta, mu_f` (`units.py:120`). Implementation: torch, once per scene. Cost: nil.

### 3.2 The hex element and its 21 modes (`hex.py`)

The unit trilinear hex has 8 corners $\xi_k \in \{-1, +1\}^3$ and 8 Gauss points $\xi_q = \xi_k / \sqrt{3}$ with weights $1/8$. The corner positions decompose into a Hadamard basis: translation, three affine and four warping modes (derivation eq. 8.1 to 8.3):

$$ t_c = \tfrac18\sum_k x_{c,k},\qquad \alpha_c^{a} = \tfrac18\sum_k \xi_k^{a}\, x_{c,k},\qquad \omega_c^{ab} = \tfrac18\sum_k \xi_k^{a}\xi_k^{b}\, x_{c,k},\qquad \omega_c^{123} = \tfrac18\sum_k \xi_k^{1}\xi_k^{2}\xi_k^{3}\, x_{c,k} \tag{8.2} $$

The code scales the 21 non-translation values by $2/h$, so the first three modes are the columns of the centre deformation gradient, and the deformation gradient at any $\xi$ is linear in the modes (eq. 8.4):

$$ F_c(\xi) = \bigl[\varphi_c^1\ \varphi_c^2\ \varphi_c^3\bigr],\qquad \varphi_c^{a}(\xi) = \alpha_c^{a} + \omega_c^{ab}\xi^{b} + \omega_c^{ad}\xi^{d} + \omega_c^{123}\xi^{b}\xi^{d},\qquad \operatorname{vec} F_c(\xi_q) = \Gamma_q\, m_c $$

```python
# hex.py:71-85
def _p_modes() -> torch.Tensor:
    xi = XI_CORNERS
    rows = [xi[:, 0], xi[:, 1], xi[:, 2], xi[:, 0] * xi[:, 1], xi[:, 0] * xi[:, 2], xi[:, 1] * xi[:, 2],
            xi[:, 0] * xi[:, 1] * xi[:, 2]]
    return torch.stack(rows) * (2.0 / 8.0)  # 1/8 Hadamard projection times the 2/h scale

P_MODES = _p_modes()  # [7,8]  m[v] = sum_k P_MODES[v,k] x_k

# hex.py:151-171
def modes(x_cells, hc):            # [C,8,3] -> [C,7,3] world vectors
    return torch.matmul(hc.P_modes, x_cells)

def modes_to_gauss(dm, hc):        # mode increments [C,7,3] -> per-Gauss-point dF [C,8,3,3] (eq. 8.4)
    return torch.einsum("qij,cj->cqi", hc.Gamma, dm.reshape(dm.shape[0], 3 * MODE_COUNT)).reshape(-1, 8, 3, 3)
```

`Gq` [8,8,3] holds $\partial N_k / \partial \xi^a$ at the Gauss points times 2, so $F[r,a] = \sum_k x_k[r]\, Gq[q,k,a]$ (`hex.py:67`). Data: `HexConstants` per device. Implementation: torch matmul and einsum. Cost: `hx.modes` 0.25 to 0.4 ms (T, I), 0.01 ms (B).

### 3.3 Grid, batch layout and the cell graph (`grid.py`, `batch.py`)

A `Grid` is the topology of one body: corners on a lattice, `cells` [C,8] with the local corner order $k = 4i + 2j + l$, pin sets as whole lattice faces, patches or masks, the exposed faces as contact samples, and the cell graph. The cell graph is the network's context window: every present cell within a lattice neighbourhood of the receiver, self included, as a directed edge list sorted by destination with CSR offsets.

```python
# grid.py:69-107
NEIGHBOURHOODS = ("face", "ring1", "ring2")  # cell-graph context windows (A05): 7, 27 or 125 edges per interior cell

def cell_graph(cbase, counts, neighbourhood):
    offsets = neighbourhood_offsets(neighbourhood)          # [n,3] lattice offsets, the cell itself included
    ...
    nb = cbase[:, None, :] + pad + offsets[None, :, :]      # [C,n,3] padded indices
    src = cell_id[nb[..., 0], nb[..., 1], nb[..., 2]]       # [C,n], -1 where absent
    dst = torch.arange(C)[:, None].expand(C, offsets.shape[0])
    keep = src >= 0
    edges = torch.stack([src[keep], dst[keep]])             # sorted by dst because rows are dst-major
    edge_offsets[1:] = keep.sum(1).cumsum(0)
    edge_rest = (cbase[edges[0]] - cbase[edges[1]]).to(torch.float32)
    return edges, edge_offsets, edge_rest
```

`Batch._layout` (`batch.py:191`) concatenates the grids: cells, edges and samples are shifted by the object offsets, `edge_offsets` is rebuilt as one CSR, `corner_obj` and `cell_obj` map rows to objects, `flags` = `[exposed (6) | fixed_flags (8)]` per cell, and `groups` collects the objects that share one grid key (one fusion factor per group). The lumped `mass` is one eighth of a cell per incident cell. Implementation: torch index ops, once per scene; grids are cached in `GridCache` (bounded LRU, 256 grids). Cost: outside the per-iteration budget.

### 3.4 The step: prepare, query, commit, advance (`step.py`)

The step is the integrator. `prepare` builds the step constants, `query` runs one iteration, `commit` makes the iteration's candidate the state, `advance` closes the physical step.

```python
# step.py:560-596, prepare (shortened)
Y = batch.X + batch.V + batch.material.g[batch.corner_obj]
batch.Y = torch.where(batch.pinned[:, None], batch.X, Y)
batch.m_Y = hx.modes(batch.Y[batch.cells], batch.hc)
m_prev, _F_prev = physics.modes_and_center(batch.X, batch)
batch.m_prev = m_prev
F_prev_q = hx.gauss_deformation(batch.X[batch.cells], batch.hc)
batch.C_prev = hx.mat3_tn(F_prev_q, F_prev_q)
batch.R_ref = reference_rotation(batch.X, batch.ref_corners)
batch.c_n = physics.centroid(batch, batch.X)  # step constants of the free-body centroid target (7.11)
batch.cdot_n = physics.centroid(batch, batch.V)
cand = batch.Y.clone()
...  # candidate noise (training)
batch.x = torch.where(rows[:, None], cand, batch.x)
batch.pairs = contact.detect(batch, batch.X, batch.V, capacity=self.pair_capacity)   # CONTACT
E, gX = physics.energy_and_grad(batch, batch.x)
batch.E, batch.gX = E, gX
```

```python
# step.py:243-278, query (the main chain)
x = batch.x
m_c, F_c = physics.modes_and_center(x, batch)
R = frames(F_c.detach().float(), batch.R_ref[batch.cell_obj].float()).to(x.dtype)  # float32 Warp kernel
if self.gradient_input == "local":
    g = batch.gX.detach().masked_fill(batch.pinned[:, None], 0.0)
    g_m = 2.0 * hx.modes(g[batch.cells], batch.hc)
else:
    g_m = self.fusion.project_gradient(batch, batch.gX)
feats = features(batch, x, R, m_c, F_c, g_m, self.node_features, self.edge_features, self.sender)
out = self.net(feats, batch.edges, batch.edge_offsets, batch.cell_obj)
...
dm_world = torch.einsum("cab,cvb->cva", R, out.step[:, None, None] * out.corr)
...
d = self.fusion.fuse(batch, hx.modes_to_gauss(dm_world, batch.hc), centroid_target=fusion_target)
cand = x + d
```

```python
# step.py:540-547, commit: a body whose energy after the iteration is not finite keeps its previous state
keep = ~torch.isfinite(out.E_after)  # [O]
rows, cells = keep[batch.corner_obj][:, None], keep[batch.cell_obj][:, None, None]
batch.x.copy_(torch.where(rows, batch.x, out.cand_after.detach()))
batch.E.copy_(torch.where(keep, batch.E, out.E_after.detach()))
batch.gX.copy_(torch.where(rows, batch.gX, out.gX_after))
batch.hist_grad.copy_(torch.where(cells, batch.hist_grad, out.g_world))
batch.hist_update.copy_(torch.where(cells, batch.hist_update, out.dm_world))
batch.hist_valid.fill_(True)

# step.py:657-669, advance
X_new = torch.where(rows, batch.x, batch.X)
X_prev_new = torch.where(rows, batch.X, batch.X_prev)
V_new = torch.where(rows, X_new - X_prev_new, batch.V)
...  # pinned rows take the prescribed positions and velocities
batch.X, batch.X_prev, batch.V = X_new, X_prev_new, V_new
self.prepare(batch, sel, gens)
```

Three tiers of work: job constants (grid tensors, material, factors), step constants (`Y`, `m_Y`, `m_prev`, `C_prev`, `R_ref`, pairs, the one energy pass), and per-iteration quantities (modes, frames, projected gradient, features, network, fusion, candidate energy). Frames are recomputed every iteration and never carried. Cost: `prepare` 13.5 ms per physical step on the 128k scene, of which detection 9.5, the energy pass 1.9 and the Picard check 1.3 (T and I); per iteration the step's own bookkeeping (modes, residual, inverted cells) is about 1 ms (T, I) and 0.08 ms (B).

### 3.5 The incremental potential: elastic, damping, inertia (`physics.py`, `energy_kernel.py`)

Per object, in normalised units (`physics.py:130`):

$$ E = \sum_c \mathrm{mu\_scale}_o \sum_{q=1}^{8} w_q \Bigl[\psi(F_{cq}) + \tfrac12\,\eta\,\lVert F_{cq}^{\top}F_{cq} - C^{\mathrm{prev}}_{cq}\rVert_F^2\Bigr] + \sum_i \tfrac12\,\mathrm{rho}\,m_i\,\lVert x_i - Y_i\rVert^2 + E_{\mathrm{contact}} $$

$$ \psi(F) = \tfrac12 (I_C - 3) + \tfrac12\,\lambda_{\mathrm{NH}}\,(J - 1)^2 - (J - 1),\qquad I_C = \lVert F\rVert_F^2,\quad J = \det F,\quad \lambda_{\mathrm{NH}} = \frac{\lambda}{\mu} + 1 $$

$$ P = \frac{\partial\psi}{\partial F} = F + \bigl(\lambda_{\mathrm{NH}}(J - 1) - 1\bigr)\operatorname{cof}(F),\qquad \frac{\partial \psi_d}{\partial F} = 2\eta\, F\,(F^{\top}F - C^{\mathrm{prev}}),\qquad g_k = \mathrm{mu\_scale}\sum_q w_q\,(P + 2\eta F D)\,Gq[q,k] $$

This is the stable Neo-Hookean density with Newton's parameter mapping and $\mu = 1$, zero at $F = I$. The damping is VBD's metric damping against the step-start shape. At an inverted quadrature point ($J \le 0$) $\lambda/\mu$ is stiffened to $10 \max(1, \lambda/\mu)$ (`physics.effective_lambda`, `physics.py:67`). Pinned corners contribute no inertia.

```python
# physics.py:78-84
def stable_neo_hookean(F: Tensor, lam: Tensor) -> Tensor:
    I_C = (F * F).sum((-1, -2))
    J = torch.linalg.det(F)
    lam_nh = effective_lambda(lam, J) + 1.0
    return 0.5 * (I_C - 3.0) + 0.5 * lam_nh * (J - 1.0) ** 2 - (J - 1.0)

# physics.py:101-119
def elastic_damping(batch, x: Tensor) -> tuple[Tensor, Tensor]:
    F = hx.gauss_deformation(x.index_select(0, batch.cells.reshape(-1)).view(-1, 8, 3), batch.hc)  # [C,8,3,3]
    m = batch.material
    lam = m.lam[batch.cell_obj]
    scale = m.mu_scale.to(x.dtype)[batch.cell_obj]
    w = batch.hc.weights
    E_el = scale * (w * stable_neo_hookean(F, lam[:, None])).sum(-1)
    C_now = hx.mat3_tn(F, F)
    eta = m.eta[batch.cell_obj]
    E_damp = scale * (0.5 * eta * (w * ((C_now - batch.C_prev) ** 2).sum((-1, -2))).sum(-1))
    return E_el, E_damp

def inertia(batch, x: Tensor) -> Tensor:
    rho = unit_rho(batch.material)[batch.corner_obj]
    e = 0.5 * rho * batch.mass * ((x - batch.Y) ** 2).sum(-1)
    return e.masked_fill(batch.pinned, 0.0)

# physics.py:130-135
def energy(batch, x: Tensor) -> Tensor:
    E = _seg(elastic_damping_total(batch, x), batch.cell_obj, batch.cell_off, batch.O) + _seg(
        inertia(batch, x), batch.corner_obj, batch.corner_off, batch.O)
    return E + contact_energy(batch, x)
```

The Warp kernel does the same per cell with analytic corner forces, one thread per cell:

```python
# energy_kernel.py:79-97 (inside elastic_damping_kernel)
for q in range(8):
    F = wp.mat33(0.0)
    for k in range(8):
        F += wp.outer(wp.vec3(X[k, 0], X[k, 1], X[k, 2]), Gq[q, k])
    J = wp.determinant(F)
    lam_q = lam_o
    if inv_factor > 0.0 and J <= 0.0:  # inverted point: the stiffened lambda (physics.effective_lambda)
        lam_q = inv_factor * wp.max(1.0, lam_o)
    lam_nh = lam_q + 1.0
    Jm1 = J - 1.0
    psi = 0.5 * (wp.ddot(F, F) - 3.0) + 0.5 * lam_nh * Jm1 * Jm1 - Jm1
    D = wp.transpose(F) * F - C_prev[c, q]
    psi_d = 0.5 * eta_c * wp.ddot(D, D)
    E += wq * (psi + psi_d)
    P = F + (lam_nh * Jm1 - 1.0) * cofactor(F) + (2.0 * eta_c) * (F * D)  # first Piola stress plus damping
    for k in range(8):
        g = wq * (P * Gq[q, k])
        G[k, 0] = G[k, 0] + g[0]; G[k, 1] = G[k, 1] + g[1]; G[k, 2] = G[k, 2] + g[2]
```

Two entry points use it. `ElasticDamping(torch.autograd.Function)` (`energy_kernel.py:224`) returns per-cell energies and keeps the [C,8,3] corner gradients for the backward, so training and inference share one kernel. `energy_and_grad_warp` (`energy_kernel.py:252`) is the fused inference pass: one zero fill and three launches (cells, contact pairs, corners) give the per-object energy and the full corner gradient:

```python
# energy_kernel.py:252-265
buf = torch.zeros(3 * N + O, dtype=x.dtype, device=x.device)  # one fill for both accumulators
grad_x, energy = buf[: 3 * N].view(N, 3), buf[3 * N :]
_launch_cells(batch, x, None, None, energy, grad_x)
pairs = batch.pairs
if pairs is not None and pairs.count > 0:
    launch_contact(batch, x, pairs, R_SAMPLE, energy, None, grad_x)     # CONTACT
_launch_corners(batch, x, energy, grad_x)
return energy, grad_x
```

`physics.energy_and_grad` (`physics.py:150`) picks the path: the fused Warp pass when $x$ carries no graph (inference, and the input gradient of the next iteration), the torch energy with the analytic Warp gradient when the loss graph must be kept. Data: `Batch.cells`, `cell_obj`, `C_prev`, `Y`, `mass`, `pinned`, `Material.lam, eta, rho, mu_scale`. Implementation: Warp on float32 CUDA, torch reference on CPU and float64. Cost: elastic plus damping 0.08 ms and inertia 0.03 ms per iteration on the 128k scene (T, I); on the beam the fused pass is inside the 0.11 ms of unattributed Warp time (B). The expensive part of `energy_and_grad` in the profile is the contact term, 4.1 to 4.7 ms, measured on the torch path that the Warp contact kernel has since replaced in training.

### 3.6 Cell frames (`frames.py`)

Every iteration recomputes the frame $R_c$ of each cell, the closest proper rotation of the centre deformation gradient $F_c$: a converged Jacobi eigen-solve of $F^{\top}F$, a reflection of the smallest singular direction when $\det F < 0$, six scaled Newton polar iterations, and a tie-break against the body's reference frame `R_ref` (`frames.py:4-8`). Frames are detached constants: the network's inputs are rotated into them, its outputs rotated back with them.

```python
# frames.py:101-120 (wrapper); frames_kernel at frames.py:85
def frames(F: torch.Tensor, R_ref: torch.Tensor) -> torch.Tensor:
    """Closest proper rotation of each F [C,3,3] float32; R_ref [C,3,3] breaks ties. Returns R [C,3,3], detached."""
    ...
    wp.launch(frames_kernel, dim=count, inputs=inputs, stream=wp.stream_from_torch(torch.cuda.current_stream(F.device)))
    return R
```

Implementation: one float32 Warp kernel, no backward. Cost: 0.03 ms (T, I), 0.002 ms (B); the torch version measured 14.6 ms per 64k cells against 0.09 ms for the kernel.

### 3.7 The fusion and the projected gradient (`fusion.py`, `multigrid.py`)

The network's per-Gauss-point target increments $\Delta F_{c,q} = \Gamma_q\,\Delta m_c$ are fused into one corner displacement by weighted least squares (derivation eq. 8.5, 3.6):

$$ d = \arg\min_d\ \tfrac12 \sum_c \sum_q w_q \bigl\lVert G_{c,q}\, d - \operatorname{vec}\Delta F_{c,q}\bigr\rVert^2 \ \text{ s.t. } d_p = d_p^{\mathrm{presc}},\qquad K_{ff}\, d_f = B_f^{\top} W\,\Delta F - K_{fp}\, d_p,\qquad K = B^{\top} W B = I_3 \otimes K_s $$

$K_s$ is one scalar matrix per grid shape, assembled from one identical 8 by 8 cell block $A_{kl} = \sum_q w_q\, g_{q,k}\cdot g_{q,l}$ (`fusion.py:50-65`). On a box grid it is exactly the Kronecker sum $K_x \otimes M_y \otimes M_z + M_x \otimes K_y \otimes M_z + M_x \otimes M_y \otimes K_z$ of 1D stiffness and mass matrices, solved exactly by fast diagonalisation (`KronFactor`, `fusion.py:102`). The gradient the network receives is the gradient of $\Phi_n$ pulled back through the fusion (eq. 5.2) and projected to the modes:

$$ g_m = \Gamma^{\top} W B\, K_{ff}^{-1}\, \nabla\Phi_n(x)\big|_{\mathrm{free}},\qquad \nabla\Psi = 0 \iff \nabla\Phi_n = 0 \ \text{(Proposition 5.1)} $$

For a free body $K$ is singular on the three translations and the right-hand side is orthogonal to them, so the shape solve is translation free (pseudo-inverse, or one reference corner fixed) and `fuse` completes each free body with the rigid translation of eq. 7.21, which makes the centroid land exactly on the target:

$$ t = c_t - c(x_k) - c(\hat d),\qquad c(x) = \frac{1}{M_{\mathrm{tot}}}\sum_i m_i x_i $$

```python
# fusion.py:650-674, _fuse_batched (training and v5 scenes)
contrib = torch.einsum("q,cqra,qka->ckr", hc.weights, dF, hc.Gq)  # [C,8,3]   B^T W dF per cell slot
rhs = torch.zeros(batch.N, 3, ...).index_add_(0, batch.cells.reshape(-1), contrib.reshape(-1, 3))
d = solver.solve(rhs)                                                 # BatchedKron or BatchedSparse (cuDSS)
if centroid_target is not None:
    m = (unit_rho(batch.material).double()[o] * batch.mass.double()).masked_fill(~batch.free_objects[o], 0.0)
    M = physics._seg(m, o, batch.corner_off, batch.O)
    w = (m / M.clamp_min(1e-300)[o])[:, None]           # [N,1], zero on the pinned objects' rows
    c_x = physics.centroid(batch, batch.x.detach()).to(dF.dtype)
    c_d = physics._seg(w.to(dF.dtype) * d, o, batch.corner_off, batch.O)
    shift = (centroid_target - c_x - c_d).masked_fill(~batch.free_objects[:, None], 0.0)
    d = d + shift[o]
return d

# fusion.py:686-697, project_gradient (batched path)
mean = physics._seg(gX, o, batch.corner_off, batch.O) / counts[:, None]
g = torch.where(free_rows[:, None], gX - mean[o], gX)              # drop the translation component of free bodies
z = solver.solve(g)                                                 # K_ff^-1 gX_free, zero on pinned corners
dFz = torch.einsum("ckr,qka->cqra", z[batch.cells], hc.Gq) * hc.weights[:, None, None]   # W B z
return torch.einsum("qij,cqi->cj", hc.Gamma, dFz.reshape(batch.C, 8, 9)).reshape(batch.C, MODE_COUNT, 3)
```

Solver choice (`Fusion.factor`, `fusion.py:561`): `KronFactor` for a box grid with one lattice face pinned, both faces of one axis, or no pins; otherwise cuDSS through nvmath-python (`SparseFactor`, `fusion.py:330`) up to 300k free corners; `MultigridFactor` (`multigrid.py:185`: Chebyshev-Jacobi V-cycle PCG, 8 fixed iterations, Warp CSR kernels, CUDA-graph safe) beyond that or when forced; `DenseFactor` on the CPU and as the test reference. `Fusion(batched=True)`, the training default, solves every group in one call (`BatchedKron` or one cuDSS factorisation of the block-diagonal matrix, `BatchedSparse`). Both sparse solves sit in `_SparseSolve(torch.autograd.Function)` whose backward is the same solve ($K$ is symmetric). Data: `Grid` (cells, free, pinned, ref corners), `Batch.groups`, `HexConstants`. Implementation: torch matmuls (Kron), cuDSS, or Warp (multigrid). Cost: `fuse` 1.1 ms and `project_gradient` 1.2 ms on the 128k scene with the batched cuDSS solve (T, I; the solves themselves 0.55 and 0.8 ms); 0.062 and 0.065 ms on the beam with Kron (B).

### 3.8 Features (`features.py`)

All inputs are rotation invariant: every vector is expressed in the receiving cell's frozen frame. The node vector has 142 values; the contact encoder appends 17.

| Block | Width | Content | Code |
| --- | --- | --- | --- |
| `m_c` | 21 | the current 21 modes in the cell frame | `features.py:81` |
| `m_Y - m_c` | 21 | inertial offset: predictor minus current | `:82` |
| `m_c - m_prev` | 21 | physical change since the step start | `:83` |
| `g_m` | 21 | projected gradient divided by its per-object RMS, clipped to plus or minus 10 | `:84` |
| `hist_grad`, `hist_update` | 21 + 21 | the previous iteration's projected gradient and achieved update, same scaling, zero when invalid | `:85-86` |
| flags | 14 | 6 exposed-face flags, 8 pinned-corner flags | `:87` |
| scalars | 2 | log of the object's RMS of `g_m`, history-valid bit | `:88-89` |
| contact | 17 | the pooled contact vector of the cell (section 3.9), 16 channels plus count over 24 | appended by `ContactEncoder` |

```python
# features.py:95-118, edge_features: the 24 values per directed edge, receiver frame
src, dst = edges
Rt_dst = R.transpose(1, 2)[dst]
edge_attr = torch.cat(
    [
        edge_rest,                                               # rest lattice offset src - dst (3)
        torch.einsum("eab,eb->ea", Rt_dst, center[src] - center[dst]),   # current centre offset in the receiver frame (3)
        mat3(Rt_dst, R[src]).flatten(1),                         # R_i^T R_j (9)
        mat3(Rt_dst, F_c[src]).flatten(1),                       # R_i^T F_j (9)
    ],
    -1,
)
```

With the "pair" edge module the sender's 21 modes in the receiver frame, $R_i^{\top} m_j$, are added per edge (`edge_sender` [E,21]). `cond` [O,7] are the conditioning channels. Tokens [Q,23] are built by `contact.contact_tokens` (section 3.11). Data: `Batch.edges`, `edge_rest`, `flags`, `m_Y`, `m_prev`, history. Implementation: torch elementwise chains; compiled in the rollout path. Cost: 12.3 ms per update on the 128k scene (edge 6.5, node 4.3, tokens 1.2), which is 8 % of T and 20 % of I; 0.21 ms (B).

### 3.9 The network (`network.py`, `csr_attention.py`)

The network is a graph transformer over cells with FiLM conditioning per object, edge-dependent attention, and a contact encoder per cell.

**Contact encoder** (`ContactEncoder`, `network.py:157`). Tokens [Q,23] pass a 2-layer MLP to width 64, one self-attention layer over the tokens of the same cell (the token pairs come from `within_range_pairs(token_offsets)`), an FFN, then mean and max pooling per cell (or $k$ learned slot queries, `contact_pooling = "query_slots"`), a zero-initialised linear to 16 channels, plus the token count over 24. A cell without tokens gets zeros. Padded rows of the capacity layout get a score of $-10^{30}$ and are excluded from the pooling.

**Layer** (`Layer`, `network.py:271`), pre-LayerNorm with FiLM on both branches:

$$ n_i = \mathrm{LN}(x_i)(1 + \gamma_1) + \beta_1,\qquad s_{ij} = \frac{q_i \cdot k_j}{\sqrt D} + b(e_{ij}),\qquad w_{ij} = \operatorname{softmax}_{j \in \mathcal N(i)} s_{ij},\qquad \mathrm{msg}_i = \sum_j w_{ij}\,(v_j + U e_{ij}) = \sum_j w_{ij} v_j + U \sum_j w_{ij} e_{ij} $$

```python
# network.py:292-318, Layer.forward (shortened)
g1, b1, g2, b2 = self.film(cond).chunk(4, -1)  # cond [C,W] per cell
n = self.attention_norm(x) * (1 + g1) + b1
q, k, v = self.qkv(n).view(C, 3, self.heads, -1).unbind(1)
if self.edge_update is not None:          # a02: e = e + MLP(n[dst], n[src], e), the receiver and sender blocks per cell
    ...
msg, agg = csr_attention(q, k, v, edges, offsets, self.edge_bias(e), edge_code=e)  # [C,H,D], [C,H,96]
U = self.edge_val.weight.view(H, D, -1)
msg = msg + torch.bmm(agg.transpose(0, 1), U.transpose(1, 2)).transpose(0, 1) + self.edge_val.bias.view(H, D)
x = x + self.out_projection(msg.reshape(C, -1))
n = self.ffn_norm(x) * (1 + g2) + b2
return x + self.ffn(n), e
```

```python
# network.py:91-108, csr_attention (torch reference; the CUDA path is csr_attention_warp)
src, dst = edges
score = (gather(q, dst) * gather(k, src)).sum(-1) / math.sqrt(D)  # [E,H]
val = gather(v, src)
score = score + score_bias
lengths = offsets[1:] - offsets[:-1]
m = torch.segment_reduce(score, "max", lengths=lengths, initial=-1e30)
w = (score - m.repeat_interleave(lengths, 0)).exp()
den = torch.segment_reduce(w, "sum", lengths=lengths, initial=0.0).clamp_min(1e-12)
w = w / den.repeat_interleave(lengths, 0)
out = torch.segment_reduce(val * w[..., None], "sum", lengths=lengths, initial=0.0)
agg = torch.segment_reduce(w[:, :, None] * edge_code[:, None, :], "sum", lengths=lengths, initial=0.0)
```

**Edge code** $e_{ij}$ [E,96]: "a02" (100 of the saved configurations) encodes the 24 geometry values with an MLP and refines $e_{ij}$ inside every layer with MLP$(n_i, n_j, e_{ij})$, zero-initialised last layer; "pair" is one MLP on geometry, receiver modes and sender modes without hidden states (`PairEdge`, `network.py:248`).

**Forward and heads** (`Net._forward`, `network.py:501`): contact vector, node encoder (142 + 17 to W, or "add": project the contact vector to W and add), edge code, conditioning MLP, `num_layers` identical layers, LayerNorm, then `correction_head` (W to 21) and `step_head` (W to 1). The correction forms (`correction_direction`):

$$ \text{squash: } \frac{r}{\sqrt{1 + \lVert r\rVert^2}}\cdot \mathrm{cap}\,\sigma(s);\quad \text{unit: } \frac{r}{\sqrt{\lVert r\rVert^2 + \epsilon^2}}\cdot \mathrm{cap}\,\sigma(s);\quad \text{cell\_norm (default): } \frac{r}{\sqrt{\lVert r\rVert^2 + \epsilon^2}}\cdot e^{s};\quad \text{global\_norm: } \frac{r}{\mathrm{RMS}_{\mathrm{body}}(r)}\cdot e^{\ell_{\mathrm{body}}} $$

with $r$ the raw 21-vector, $s$ the per-cell step head, $\ell$ one log norm per body. The world-axis mode increment is $\Delta m_c = R_c\,(\mathrm{step}_c\,\mathrm{corr}_c)$ (`step.py:268`). All output heads are zero-initialised, so a fresh network leaves the candidate at $Y$.

Sizes: width 192, 6 heads, edge hidden 96, contact width 64; `num_layers` 1 by default, 2 or 3 in some arms; context window ring1 (27 edges per interior cell) by default, face (7) and ring2 (125) as options. Data: `Features`, `Batch.edges`, `edge_offsets`, `cell_obj`. Implementation: torch with the layers compiled by inductor; the attention primitive is the Warp CSR kernel set (an autograd Function in training, a custom op in inference). Cost: the network is 28.7 ms per update on the 128k scene, 19 % of T (the layer 23.6, contact encoder 1.9, edge encoder 1.5, node encoder 0.8, heads 0.5); 27.4 ms, 46 % of I; 0.51 ms, 50 % of B (the layer 0.32, of which the CSR attention 0.11). The backward pass, 80 ms, is 54 % of T, and 41 of its 74 kernel ms are GEMMs. The edge chain (features plus edge code plus the per-edge parts of the layer and its backward) is about 43 % of an update at 2.5 M edges.

### 3.10 Free-body translation (`step.py` centroid targets, `global_translation.py`)

The 21 modes exclude the rigid translation of a body, and the fusion cannot move the centroid of a body without pins (eq. 7.1). Blending toward the inertial prediction would make a resting body fall through its support (derivation section 7.3), so every iteration gives `fuse` a centroid target computed from the contact force of the current candidate. With $\Delta t = 1$ and corner masses $\mathrm{rho}\, m_i$:

$$ c_{\mathrm{rig}}(x_k) = c_n + \dot c_n + g + \frac{F_{\mathrm{con}}(x_k)}{M_{\mathrm{tot}}} \tag{7.11} $$

$$ r_{\mathrm{tr}}(c) = M_{\mathrm{tot}}\,(c - c_n - \dot c_n - g) - F_{\mathrm{con}},\qquad \Bigl(M_{\mathrm{tot}} I_3 + \sum_{i\ \mathrm{active}} k_e\, n_i n_i^{\top}\Bigr)\Delta c = -\,r_{\mathrm{tr}}\bigl(c(x_k)\bigr),\qquad c_t = c(x_k) + \Delta c \tag{7.14, 7.15} $$

`translation = "picard"` uses 7.11 directly and contracts only when $\sum_{\mathrm{active}} k_e / M_{\mathrm{tot}} < 1$ (eq. 7.13); `"implicit_contact"` is the Newton step 7.15, with the coupled $3O \times 3O$ solve when body pairs exist (`contact.translation_hessian`), a trust region, and the same fixed point; `"learned"` (97 of 100 saved configurations) reads the target from `GlobalTranslation`.

```python
# step.py:496-498, _newton_centroid_target (single-floor branch)
r_tr = M_tot[:, None] * (c_x - c_rig)  # eq. 7.14 at c(x_k)
A = M_tot[:, None, None] * torch.eye(3, dtype=x.dtype, device=x.device)[None] + H
c_t = c_x - _solve3(A, r_tr)
```

The learned head: the final cell embeddings of the body's contact cells (or all cells), plus 18 kinematic values per cell and 9 per body in the body frame, are pooled per body by 8 learned slot queries, two dense transformer layers run over all slots of the scene with a same-body bias, and one read-out query per body emits the raw output; in `lognorm` mode (default) a direction and the log of the length, $t = R_{\mathrm{ref}}\, e^{r_3}\, r_{0:3} / \sqrt{\lVert r_{0:3}\rVert^2 + \epsilon^2}$, $c_t = c(x_k) + t$ (`step.py:361`, `global_translation.py:1-60`). The contact-cell set has a data-dependent shape, so this path synchronises with the host. Data: `Batch.c_n`, `cdot_n`, `R_ref`, `free_objects`, `Pairs`, `NetOutput.hidden`. Implementation: torch. Cost: 8.4 ms per iteration on the 128k scene (T 6 %, I 14 %): translation module 3.4, contact force 2.6, active stiffness 1.2, features 0.6, with 21 ms of CPU wait on the host synchronisations.

### 3.11 Contact (`contact.py`, `contact_kernel.py`): the part to be refactored

This section is short on purpose. The facts are in `friction_review.md` and `friction_concerns.md` of the sibling task folder `nio-correctness-review/fable/`, and this part is slated for replacement.

**Detection** (`contact.detect`, `contact.py:271`), once per physical step at the step-start shape $X$ with the velocity margin $r + \lvert v\rvert$: samples are the exposed face centres with radius $r = 0.5$ cells; partners are the object's plane, and the nearest `M_PAIR = 4` of the static discs, the scene's static quads (`wp.mesh_query_point_no_sign`) and the other bodies' surface meshes (one `wp.Mesh` per body refit every step, `wp.mesh_query_point_sign_parity` with 3 rays). A partner is kept when its normal opposes the face normal, the surface distance minus $r$ is below the margin, and the closest point's lateral offset is below $r$. The result is the `Pairs` list, frozen for the $K$ iterations; no self-contact.

**Energy** per pair (`pair_energies`, `contact.py:689`), with $d = r - \mathrm{gap}$, $\delta$ the step displacement relative to the partner's material point, $u$ its tangential part:

$$ E_n = \tfrac12 k_e\,\mathrm{relu}(d)^2,\qquad E_d = \tfrac12 k_d\,\mathrm{relu}(-n\cdot\delta)^2\,[d > 0],\qquad E_f = \mu_f\, f_n\, f_0(\lVert u\rVert),\quad f_n = k_e\,\mathrm{relu}(d)\ \text{(detached)},\quad f_0(y) = \begin{cases} -\dfrac{y^3}{3\varepsilon^2} + \dfrac{y^2}{\varepsilon} + \dfrac{\varepsilon}{3} & y < \varepsilon \\ y & y \ge \varepsilon \end{cases} $$

```python
# contact.py:700-709
pen = torch.relu(d)
active = (d > 0).to(x.dtype)
vn = (n * delta).sum(-1)
E_n = 0.5 * ke * pen**2
E_d = 0.5 * kd * torch.relu(-vn) ** 2 * active
u = delta - vn[:, None] * n
y = (u * u).sum(-1).clamp_min(1e-24).sqrt()  # zero gradient at u = 0
f_n = (ke * pen).detach() if load is None else load
E_f = mu_f * f_n * _f0(y, eps)
return E_n, E_d, E_f
```

Geometry per kind (`_geometry`, `contact.py:664`): plane and disc keep the detection point and normal; a static face re-projects the closest point on its constant quad every evaluation with the detection normal; a body pair rebuilds the partner point from the partner's current corners with held closest-point weights and the current quad normal, so the forces on the two bodies are equal and opposite. **Tokens** (`contact_tokens`, `contact.py:826`): 23 channels per pair in the owning cell's frame: sample position, partner point, partner normal, gap over $r$, approach rate, partner radius ratio, log1p kappa, beta, mu_f, kind one-hot, a self flag that is always zero, log mass ratio and the partner's previous-step velocity. **Stiffness** (`pair_stiffness`, `active_stiffness`, `translation_hessian`, `contact.py:746-824`) feeds the centroid Newton step. Implementation: detection = Warp mesh queries plus torch ranking; energy and gradient = one Warp kernel per pair row (`contact_pair_kernel`, `contact_kernel.py:94`) behind `ContactEnergy(torch.autograd.Function)`, torch reference otherwise; token geometry = `pair_geometry_kernel` without a graph, torch with one. Cost: detection 9.5 ms per physical step on the 128k scene (8,937 pairs; 15.9 % of an inference iteration when amortised at K = 4 as the profile did); contact energy 4.1 to 4.7 ms per iteration on the torch path of the profile; tokens 1.2 ms; contact encoder 1.9 ms; the penetration guard of the runner 4.4 ms of host synchronisation per iteration.

### 3.12 Loss, optimiser and schedule (`validation.py`, `train.py`)

Per object, with the floor from section 3.1 and `scale` detached:

$$ \mathcal L = \operatorname{asinh}\!\Bigl(\frac{E_{\mathrm{after}}}{s}\Bigr) + w\, \operatorname{asinh}\!\Bigl(\mathrm{relu}\Bigl(\frac{E_{\mathrm{after}} - E_{\mathrm{before}}}{s}\Bigr)\Bigr),\qquad s = \max(\lvert E_{\mathrm{before}}\rvert, \mathrm{floor}) $$

```python
# validation.py:74-80, local_objective
scale = (torch.maximum(E_before.abs(), floor) if scale_mode == "before" else floor.expand_as(E_before)).detach()
change = (E_after - E_before.detach()) / scale
increase = torch.relu(change)
if bounded:
    increase = torch.asinh(increase)
main = torch.asinh(E_after / scale) if form == "energy" else torch.asinh(change)
return main + increase_weight * increase

# train.py:344-374, one update
out = step.query(batch)
loss_vec = local_objective(out.E_after, out.E_before, batch.material.floor, cfg.energy_increase_weight,
                           cfg.bounded_increase, form=..., scale_mode=..., floor_scale=...)
mask = batch.active & torch.isfinite(loss_vec)
weights = body_loss_weights(object_cell_counts(batch), mask, getattr(cfg, "loss_body_weight", "mean"))
loss = (loss_vec.masked_fill(~mask, 0.0) * weights).sum()
loss.backward()
gn = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.gradient_clip_norm)
if torch.isfinite(gn):
    opt.step()
opt.zero_grad(set_to_none=True)
...
runner.commit(out)
```

The gradient reaches the network through `E_after`: the candidate energy depends on `cand = x + d`, `d` on the fusion solve (its backward is the adjoint solve), the fusion on the proposed modes, the modes on the heads. `E_before` and the history are detached. Options: `loss_form` "energy" or "change", `loss_scale` "before" or "floor", `loss_body_weight` "mean" or "cells". Optimiser: AdamW, weight decay 1e-6, gradient clip 1.0, learning rate constant by default (1e-4) with cooldown copies, or cosine. Step cap (`train.py:95`): $\mathrm{cap} = \mathrm{max\_step\_size}\,(\mathrm{start} + (1 - \mathrm{start})\min(1, \mathrm{advanced}/\mathrm{ramp}))$ with start 0.1 and ramp 8 epochs, advancing only while the selection metric does not get worse; the cap only acts on the capped correction forms. DDP: one process per GPU, `broadcast_buffers=False`. Implementation: torch. Cost: loss 0.3 ms, clip 0.05, AdamW 1.7, backward 80.1 (54 % of T), trainer bookkeeping 4.9 ms of host synchronisations.

### 3.13 Scenes, pre-roll and guards (`scenes_v5.py`, `shapes.py`, `augment.py`, `jobs.py`, `runner.py`)

Scenes (`scenes_v5.sample_scene`, `scenes_v5.py:873`): bodies of random size, material, pose and velocity until the cell budget is reached, as boxes or voxel shapes from a per-run library of 2048 shapes (`shapes.py`), a scene-wide drift, a ground plane, static quads (walls of a well, pinned contact faces), a per-scene material band, pinned bodies with pin specs and manipulations, resting bodies placed at the contact gap, pinned beams; one world frame; a scene curriculum over the first epochs. `realise` (`scenes_v5.py:1177`) converts a scene to normalised units and builds the `Batch`, `Material` and `ContactScene`.

Epoch regime (`jobs.py:22-60`): the growth table `(K_max, H_max)` = (1,8) (2,16) (4,32) (8,64) (16,128) (32,128) advances every `growth_stage_epochs`; per scene $H \sim U\{1..H_{\max}\}$ and $K$ uniform over the powers of two with $K H \le 2048$; jobs go to ranks by longest-processing-time assignment on $K H$. Pre-roll (`runner.py:351`): at the last growth stage every queued scene first runs $n \sim U\{0..\mathrm{pre\_roll\_max\_steps}\}$ inference steps of `pre_roll_queries = 8` iterations with the epoch-start weights; the settled state is kept on the host. Augmentation (`augment.py`): multiscale trilinear random fields for initial deformations and velocities and for the candidate noise.

```python
# runner.py:627-636, _guard
energy_ok = torch.isfinite(b.E) & (b.E <= self.cfg.blowup_energy_factor * b.material.floor)
if out is not None:
    energy_ok &= torch.isfinite(out.E_after)
if not bool(energy_ok.all()):
    return "non_finite"
if self.cfg.reset_penetration_r > 0.0 and b.pairs is not None and b.pairs.count > 0:
    deepest = float(contact.penetration(b, b.x).max())          # CONTACT, one host sync
    if not deepest <= self.cfg.reset_penetration_r:
        return "penetration"
return None
```

Implementation: numpy seed streams on the host for the draws, torch for the fields; the pre-roll is the inference path. Cost: pre-roll took 29 to 49 % of the epoch wall time on rank 0 in v8 (one pre-roll iteration 80 ms on the 128k scene, about 104 s per scene); the penetration guard 4.4 ms per iteration.

### 3.14 Inference paths and CUDA graphs (`rollout.py`, `capture.py`, `newton_solver.py`)

`rollout.rollout` (`rollout.py:166`) rolls one body: `load_network` restores the configuration and the trained step cap, `Step(pair_capacity=capture)`, optional `CapturedQuery` replayed $K$ times per step, optional `compile_inference` (torch.compile of the layers, the edge encoder and the feature chains). `render_scenes.simulate` runs eager iterations on scenes, `QUERIES_PER_STEP = 8`. `newton_solver.SolverLIDO` (`newton_solver.py`) wraps the step as a Newton `SolverBase`: hex bodies are particles, pinned corners are particles of zero inverse mass, the model's infinite ground plane is the contact plane, one captured iteration per model.

```python
# capture.py:24-41, the static buffers of the captured iteration
STATE = ("x", "X", "E", "gX", "hist_grad", "hist_update", "hist_valid", "rejected", "picard_constant",
         "Y", "m_Y", "m_prev", "C_prev", "R_ref", "c_n", "cdot_n")
```

`X` is in the list because the partner's material point of a body pair is anchored to it. The learned translation gathers a data-dependent set of contact cells and cannot be captured. Cost: beam, 4k cells: eager 7.3 to 7.9 ms per iteration (launch bound, CPU enqueue 7.1 to 7.9 ms), CUDA-graph replay 1.13 ms; 128k scene, eager with the learned head: 60.1 ms per iteration, GPU bound.

## 4. Time budget

### 4.1 Training update, 128k-cell scene (settled, 8,937 pairs, 2.5 M edges), per update

| Component | GPU ms | Share | Implementation |
| --- | --- | --- | --- |
| backward pass | 80.1 | 54 % | torch autograd; GEMMs 41 of 74 kernel ms (FP32 SIMT); CSR attention backward in Warp |
| forward iteration | 62.4 | 42 % | |
| . network | 28.7 | 19 % | inductor-compiled layer 23.6 (CSR attention Warp); contact encoder 1.9; edge encoder 1.5; node encoder 0.8; heads 0.5 |
| . features | 12.3 | 8 % | torch: edge 6.5, node 4.3, contact tokens 1.2 |
| . learned translation head | 8.4 | 6 % | torch, 21 ms CPU wait on host syncs |
| . energy and gradient at the candidate | 7.2 | 5 % | contact energy 4.5 to 4.7 on the torch path of the profile; elastic plus damping 0.08 (Warp); inertia 0.03 |
| . fusion solve 1.3 + gradient projection 1.2 | 2.5 | 2 % | cuDSS batched solves 0.55 + 0.8 |
| . modes, frames, residual, inverted cells | 1.0 | 1 % | torch, frames Warp 0.03 |
| trainer bookkeeping (27 host syncs) | 4.9 | 3 % | penetration max 4.5 |
| AdamW step + zero_grad | 1.7 | 1 % | torch |
| loss 0.3, clip 0.05, commit 0.1, runner checks 0.15 | 0.6 | 0 % | torch |
| **update** | **149.5** | 100 % | |
| advance + prepare per physical step (detect pairs 9.5, energy pass 1.9, Picard check 1.3) | 15.5 | per step | Warp mesh queries + torch ranking; fused Warp energy pass |
| wall per update including advance over K = 4 | 165 | | |

### 4.2 Inference iteration, same scene (eager, no_grad, learned head), per iteration plus commit

| Component | GPU ms | Share |
| --- | --- | --- |
| network | 27.4 | 45.6 % |
| . compiled layer | 22.7 | 37.7 % |
| features | 11.9 | 19.8 % |
| learned translation head | 8.4 | 13.9 % |
| energy and gradient (contact 4.1 of it, torch path of the profile) | 7.1 | 11.8 % |
| gradient projection | 1.2 | 2.0 % |
| fusion solve | 1.1 | 1.8 % |
| modes, residual, inverted cells, frames | 0.8 | 1.4 % |
| **iteration + commit** | **60.1** | 100 % |
| advance + prepare per physical step (detect 9.5) | 15.5 | 25.8 % of one iteration |
| runner guard (penetration, host sync) | 4.5 | 7.5 % |

### 4.3 Beam, 4k cells, Kron solve, no contact pairs, per iteration

| Component | GPU kernel ms | Share |
| --- | --- | --- |
| network | 0.509 | 50 % |
| . compiled layer (CSR attention 0.106 of it) | 0.320 | 31 % |
| . contact encoder, node encoder, heads | 0.16 | 16 % |
| features (tokens 0.115, node 0.048, edge 0.019) | 0.206 | 20 % |
| gradient projection (Kron 0.029) | 0.065 | 6 % |
| fusion solve (Kron 0.030) | 0.062 | 6 % |
| inverted cells 0.036, residual 0.017, modes 0.024 | 0.077 | 8 % |
| Warp energy pass and frames (unattributed, the gap to the replay time) | about 0.11 | |
| **attributed kernel time** | **1.02** | |
| **CUDA-graph replay, per iteration plus commit** | **1.13** | |
| eager, launch bound | 7.3 to 7.9 | |

### 4.4 Warp against torch, measured on 2026-10-01 (`docs/ablation_plan_20261009.md:259`)

| Component | Warp | torch |
| --- | --- | --- |
| energy and gradient | 0.7 ms | 1.6 to 2 ms |
| frames, per 64k cells | 0.09 ms | 14.6 ms |
| CSR attention forward plus backward, 1.7 M edges | 10.2 ms | 54 ms |

Memory: 8.6 to 9.6 GB peak per process on the 128k-cell scene.

## 5. Where contact touches the rest: a map for the refactor

Contact-free modules, as the code stands: `hex.py`, `grid.py` (except the face samples), `fusion.py`, `multigrid.py`, `energy_kernel.py` except the one `launch_contact` call of the fused pass, `frames.py`, `features.node_features` and `edge_features`, `network.Layer`, `PairEdge`, the heads, `units.py` except the contact constants, `augment.py`, `jobs.py`.

| Touch point | Where | What crosses the boundary |
| --- | --- | --- |
| detection call | `step.py:595` in `prepare` | `batch.pairs = contact.detect(batch, batch.X, batch.V, capacity)`; the samples come from `Grid.samples` (exposed face centres) |
| pair record | `structs.Pairs`, `batch.pairs`, `batch.pair_layout` | the frozen list and the capacity layout the CUDA graph needs |
| energy | `physics.energy` (`physics.py:135`), `energy_and_grad_warp` (`energy_kernel.py:263`) | `contact_energy(batch, x)` added per object; `launch_contact` scatters into the same gradient buffer |
| network input | `features.features` (`features.py:151`), `network.ContactEncoder`, `Net.node_encoder` width 142 + 17 | `contact_tokens` [Q,23] with `token_offsets`; the 17 pooled channels |
| free-body translation | `Step.centroid_target`, `_newton_centroid_target`, `learned_centroid_target`, `_check_picard` | `contact_force`, `active_stiffness`, `translation_hessian`, `contact_cells`; the learned head's kinematics `log1p(sum ke / M)` and the token counts |
| step constants | `capture.STATE` (`capture.py:24`) | `X` kept as a static buffer for the body-pair anchor |
| scene data | `structs.ContactScene`, `scenes_v5.realise`, `scenes.py` | plane, static discs, static faces; resting placement at the contact gap; the kappa load floor |
| batch caches | `Batch.body_contact`, `meshes`, `static_mesh`, `pair_layout` | per-step mesh refit; `Batch.release` frees the Warp meshes |
| guards and metrics | `runner._guard`, `validation.scene_metrics`, `report` | `contact.penetration`, `kind_penetration`, `pair_counts`, `stale_fraction`, `overflow_count` |
| units | `units.material_from_si` | `ke`, `kd`, `mu_f`, `kappa`, `beta`, `friction_eps`, the `ke r^2 S` term of the floor |
| inference check | `proposal_check.py` | fixes the pair list, anchors, loads and closest-point weights for its float64 objective |

## 6. Sources

- Code: `experiments/lido/` at `bb613eab3`; line numbers as cited.
- `experiments/lido/OVERVIEW.md`: sections 1 to 3 (method, implementation map, data flows), 8 (changes since 2026-10-09).
- `notes/fusion-integrator-derivation.md`: equations 2.1, 2.2, 3.3 to 3.6, 5.2, 7.11 to 7.21, 8.1 to 8.8.
- `docs/superpowers/specs/2026-09-30-lido-rewrite-design.md`: sections 3 to 7 (flows and data structures), 11 to 14 (v5 to v8).
- `experiments/lido/docs/profile_20261008.md`: every millisecond in this digest.
- `experiments/lido/docs/ablation_plan_20261009.md:259`: the Warp against torch table.
- Contact facts and open points: `/home/horde/Code/AI-Docs/AI-Logs/Newton/tasks/nio-correctness-review/fable/friction_review.md` and `friction_concerns.md`.
