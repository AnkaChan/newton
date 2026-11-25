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
<li><b>Nine scenes run to the end</b>, with 10 and with 30 iterations: three rigid, three deformable (cloth and tets), three coupled. The coupled
scenes use both networks in the same step, with contact forces on both sides.</li>
<li><b>One network for cloth and tets.</b> The deformable checkpoint was trained on cloth. It also drives the tet
blocks, soft and stiff, with no change.</li>
<li><b>The step is capturable.</b> Every run on this page replays a CUDA graph of one video frame of solver steps.
Captured, a step with 10 iterations takes 9 to 17 ms on these scenes, on one shared L40.</li>
<li><b>Contact</b> uses Newton's collision detection, the cubic contact law of the training, and the friction and
damping terms of <code>SolverVBD</code>. All contact numbers come from the model. Every shape has a margin of 2.5 mm.</li>
</ul>

<h2 id="read">How to read the page</h2>
<ul>
<li>Each scene has one video with three panels that play in step. Left to right: <code>SolverVBD</code> with 30
iterations (compliant ALM, its recommended mode), NeIO with 10 iterations, NeIO with 30 iterations. All three use the
same model and the same time step. The first video of the page shows all nine scenes in sequence.</li>
<li><code>SolverVBD</code> is a reference for the look only. In scenes with contact it uses another contact law
(quadratic, not cubic), so the two solvers do not minimise the same objective there and the motion can differ.</li>
<li>The NeIO runs on this page use one normalisation group per world, the grouping of the training. The ablation table
compares it with the code default (one group per articulation and per deformable).</li>
<li><b>Error left</b> is the convergence number of NeIO. For every time step: the norm of the gradient at the final
iterate, divided by the norm of the gradient at the first iteration. The table gives the median and the 90th percentile
over all steps, in percent. 100 % means no progress in that step. Lower is better.</li>
<li><b>Gradient left</b> (ablation table) is the same final gradient norm in newtons, without the division. It is the
number to use when two arms start a step at different points.</li>
<li>Time per step is the wall time of a captured step, video and state readback excluded.</li>
</ul>
"""

DIFFERENCE = """
<h2 id="difference">Difference to SolverVBD without contact</h2>
<p>Where no contact acts, <code>SolverVBD</code> minimises the same objective as NeIO: the same inertia term, the same
elastic energies, the same joint penalty with the stiffness of the model. Two comparisons were made.</p>
<p><b>Against a converged reference, over one second.</b> In two separate tests <code>SolverVBD</code> ran with 100 to
200 iterations, so that it is close to the exact minimiser of every step.</p>
<div class="scroll"><table>
<tr><th>Test</th><th>NeIO iterations</th><th>Mean difference [mm]</th><th>Largest difference [mm]</th></tr>
<tr><td>Chain of 4 links, one joint axis, 240 steps</td><td>10</td><td>3.77</td><td>15.29</td></tr>
<tr><td>Chain of 4 links, one joint axis, 240 steps</td><td>30</td><td>0.02</td><td>0.09</td></tr>
<tr><td>Hanging cloth, 625 particles, 300 steps</td><td>10</td><td>3.95</td><td>40.40</td></tr>
<tr><td>Hanging cloth, 625 particles, 300 steps</td><td>30</td><td>0.04</td><td>2.72</td></tr>
</table></div>
<p><b>Against the videos of this page, over four seconds.</b> Here <code>SolverVBD</code> runs 30 iterations and is not
converged either, and the chain of this page has alternating joint axes and moves chaotically. The differences are
therefore much larger, and they do not say which solver is closer to the exact motion.</p>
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
<li><b>All 55 runs ran to the end</b>: 9 scenes with three solvers each, and 28 ablation runs. No NeIO run blew up.</li>
<li><b>Convergence.</b> With 30 iterations the median error left is between 0.02 % and 3.1 % over the nine scenes. With
10 iterations it is between 0.6 % and 25 %. The motion at 10 iterations is close to the motion at 30 in every video.</li>
<li><b>Grasp.</b> The gripper lifts the cube in all runs. The median error left is 2.5 % (particles) and 1.7 % (bodies)
at 30 iterations, but the 90th percentile is above 100 %: in some steps the iterations make no progress. These are the
steps in which the drive targets move while the fingers press the cube.</li>
<li><b>Normalisation group.</b> One group per world is the robust choice when free bodies touch each other. On the box
stack, the gradient left is 0.51 N with one group per world and 3.7 N with one group per body. On the cloth over free
bodies it is 0.010 N against 0.031 N for the bodies. In a separate test with 10 iterations the box stack blew up with
one group per body and stood with one group per world; the original code, which groups per world, gives the same rest
heights. In scenes with one articulation or one deformable the two rules are the same thing.</li>
<li><b>Start of the iterate.</b> Starting at x + dt v leaves an equal or smaller gradient than starting at the inertial
target, in all seven scenes (for example 0.011 N against 0.023 N on the ground chain, 0.0005 N against 0.003 N on the
particles of the soft block). The error left in percent is larger for that arm only because its first gradient is small:
a body at rest starts at its rest position. Compare the two start options by the gradient left in newtons.</li>
<li><b>History.</b> Clearing the whole history at every step is equal or worse in six of seven scenes. Keeping only the
step scale is mixed: much better on the box stack (0.017 N against 0.51 N), better on the tet blocks, worse on the
grasp. No option wins everywhere; carrying the history stays the default.</li>
<li><b>Speed.</b> A captured NeIO step takes 9 to 17 ms with 10 iterations and 17 to 23 ms with 30. <code>SolverVBD</code>
with 30 iterations takes 3 to 17 ms on the same scenes. On the cloth scenes with contact, NeIO with 10 iterations costs
about as much as <code>SolverVBD</code> with 30. Nothing is optimised yet, and the GPU was shared.</li>
<li><b>A bug of the first port, now fixed.</b> A free body at rest blew up after tens of steps. The cause: the rigid
optimizer rebuilt its last update from world coordinates, and that round trip added rounding noise to a component whose
step scale had collapsed. The history now keeps the network's own body-frame step. A resting box then rests where the
original code rests it, to five digits.</li>
<li><b>Deep starting overlap is violent.</b> The cubic contact force grows with the square of the overlap. A chain that
started inside the floor (a scene error, since fixed) was thrown tens of metres. Scenes must start without deep
overlap.</li>
</ul>

<h2 id="decisions">Open decisions</h2>
<ul>
<li><b>Default group.</b> The code default is one group per articulation and per deformable. The results favour one group
per world, which is also what the checkpoints trained with. This page uses one group per world.</li>
<li><b>Default start.</b> The code default is the inertial target with gravity, as <code>SolverVBD</code>. The results
favour x + dt v slightly.</li>
<li><b>Base class.</b> <code>SolverNeIO</code> derives from <code>SolverVBD</code> to reuse its setup, detection,
truncation and velocity update unchanged. The cost: a model must still be coloured, although NeIO does not use the
colours. The alternative is to copy those parts.</li>
</ul>

<h2 id="limits">What stage 1 does not have</h2>
<ul>
<li>No training code. The solver exposes the phases a trainer needs; nothing more.</li>
<li>No ALM for joints. A joint is a plain penalty with the stiffness of the model, so its error grows with load over
stiffness.</li>
<li>No fused inference kernels. The networks run as plain torch modules.</li>
<li>No two-way attachment between a particle and a body. A held particle is a kinematic particle.</li>
<li>The two optimizer passes run in sequence. Running them as two branches of one captured graph is a reserved option.</li>
<li>The truncation of body updates (<code>rigid_soft_enable_dat</code>) is wired but has no test and no demo yet.</li>
</ul>

<p class="muted">Code: branch <code>ankac/neio-port-impl</code>, package <code>experiments/neio</code>. Design:
pull request 12 of the repository. Eighteen unit tests cover checkpoint loading, network parity, frame equivariance, the
force pass, the options, the guards and the capture.</p>
"""
