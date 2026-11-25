# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The prose of the NeIO stage 1 results page (``site.py`` adds the videos and the tables)."""

INTRO = """
<h2 id="summary">Summary</h2>
<ul>
<li><b>What this is.</b> <code>SolverNeIO</code> is a Newton solver for rigid bodies and particles. It runs the step of
<code>SolverVBD</code>: the same detection points, the same initialization, the same truncation, the same velocity
update. One thing differs. <code>SolverVBD</code> solves one small linear system per body and per particle, colour by
colour. <code>SolverNeIO</code> evaluates the forces of all bodies and particles once per iteration, and two trained
networks turn those forces into the update: NeIO rigid for the bodies, NeIO deformable for the particles.</li>
<li><b>The networks are unchanged.</b> Both checkpoints load as they are. The ported network reproduces tensors
recorded from the original code to a relative error of about 2e-6, which is float32 rounding.</li>
<li><b>Nine scenes run to the end</b>: three rigid, three deformable (cloth and tets), three coupled. The coupled
scenes use both networks in the same step, with contact forces on both sides.</li>
<li><b>One network for cloth and tets.</b> The deformable checkpoint was trained on cloth. It also drives the tet
blocks, soft and stiff, with no change.</li>
<li><b>The step is capturable.</b> Every run on this page replays a CUDA graph of one video frame of solver steps.
Captured, a step with 10 iterations takes 4 to 10 ms on these scenes, on one shared L40.</li>
<li><b>Contact</b> uses Newton's collision detection, the cubic contact law of the training, and the friction and
damping terms of <code>SolverVBD</code>. All contact numbers come from the model. Every shape has a margin of 2.5 mm.</li>
</ul>

<h2 id="read">How to read the page</h2>
<ul>
<li>Each scene shows three videos: <code>SolverVBD</code> with 30 iterations, NeIO with 10 iterations, NeIO with 30
iterations. All three use the same model and the same time step.</li>
<li><code>SolverVBD</code> is a reference for the look only. In scenes with contact it uses another contact law
(quadratic, not cubic), so the two solvers do not minimise the same objective there and the motion can differ.</li>
<li><b>Error left</b> is the convergence number of NeIO. For every time step: the norm of the gradient at the final
iterate, divided by the norm of the gradient at the first iteration. The table gives the median and the 90th percentile
over all steps, in percent. 100 % means no progress in that step. Lower is better.</li>
<li>Time per step is the wall time of a captured step, video and state readback excluded.</li>
</ul>
"""

DIFFERENCE = """
<h2 id="difference">Difference to SolverVBD without contact</h2>
<p>Where no contact acts, <code>SolverVBD</code> minimises the same objective as NeIO: the same inertia term, the same
elastic energies, the same joint penalty with fixed stiffness. The table gives the position difference between the two
recordings, over all frames and all bodies or particles. The comparison is loose: neither solver is converged to machine
precision, and a swinging chain amplifies small differences over four seconds.</p>
"""

ABLATION = """
<h2 id="ablation">Ablations</h2>
<p>Each arm changes one option against the configuration of this page and runs 30 iterations. The page configuration
is: the iterate starts at the inertial target, which includes gravity (as <code>SolverVBD</code>); one normalisation
group per world; the optimizer history is carried from one time step to the next (as the checkpoints trained).</p>
<ul>
<li><b>Group per articulation and per deformable</b>: each articulation, each free body and each cloth piece or tet
body has its own gradient scale and its own step scale. This is the default in the code today. The checkpoints
trained with one group per world.</li>
<li><b>Start at x + dt v</b>: the iterate starts without the gravity part, as in the training of the checkpoints. The
objective is the same.</li>
<li><b>History cleared each step</b>: last gradient, last update and step scale restart at every time step.</li>
<li><b>Vectors cleared, scale kept</b>: only the step scale survives a time step.</li>
</ul>
"""

CLOSING = """
<h2 id="findings">Findings</h2>
<ul>
__FINDINGS__
</ul>

<h2 id="limits">What stage 1 does not have</h2>
<ul>
<li>No training code. The solver exposes the phases a trainer needs; nothing more.</li>
<li>No ALM for joints. A joint is a plain penalty with the stiffness of the model, so its error grows with load over
stiffness.</li>
<li>No fused inference kernels. The networks run as plain torch modules.</li>
<li>No two-way attachment between a particle and a body. A held particle is a kinematic particle.</li>
<li>The two optimizer passes run in sequence. Running them as two branches of one captured graph is a reserved option.</li>
</ul>

<p class="muted">Code: branch <code>ankac/neio-port-impl</code>, package <code>experiments/neio</code>. Design:
pull request 12 of the repository. Sixteen unit tests cover checkpoint loading, network parity, frame equivariance, the
force pass, the options, the guards and the capture.</p>
"""
