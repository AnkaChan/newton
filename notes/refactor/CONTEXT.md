# NIO refactor language

The vocabulary of the NIO refactor: the Newton-native solver (`SolverNIO`) and the neural optimizers it drives.
It extends the LIDO glossary (`CONTEXT.md` of the `learned-instrinic-solver` clone) and wins where the two differ.

## Language

**Physical step**:
One implicit-Euler time step of size dt from `state_in` to `state_out`.
_Avoid_: step (alone, when an iteration is meant), frame

**Iteration**:
One update of the candidate inside a physical step; a physical step runs K iterations.
_Avoid_: query (hard rule, Anka 2026-10-23), pass, sweep

**Candidate**:
The current corner positions inside a physical step, the point the next iteration starts from.
_Avoid_: x (in prose), proposal

**Displacement**:
What one iteration returns: the change of the candidate, one vector per corner, zero on pinned corners.
_Avoid_: correction, update, delta

**Solver**:
`SolverNIO`, the Newton `SolverBase` that owns the physical state, the physical objective, the contacts and the
step loop, and is independent of any network design.
_Avoid_: step driver, wrapper, SolverLIDO

**Optimizer**:
An `NIOOptimizer` subclass, an `nn.Module` that maps the solver's physical view of a step to the displacement of
one iteration and keeps its own internal state. It may hold any parametrisation (modes, frames, fusion, graph,
none) and the solver does not know which.
_Avoid_: network (for the whole module), step, model (the Newton model is the model)

**State data**:
`NIOStateData`, the solver's physical view of one step handed to the optimizer: dt, step-start positions and velocities, inertial prediction, the iterate, the forces at the iterate, the contacts.
_Avoid_: context, batch, step data

**Physical objective**:
The incremental potential of one physical step (inertia, elasticity, damping, contact), the scalar every
iteration lowers; the solver evaluates it and its gradient.
_Avoid_: loss, energy (when the training loss is meant)

## Relationships

- A **Physical step** runs K **Iterations** on one **Candidate**.
- The **Solver** owns the **Candidate** and the **Physical objective**; the **Optimizer** owns nothing physical.
- Each **Iteration** asks the **Optimizer** for one **Displacement**, then the **Solver** evaluates the **Physical objective** at the new **Candidate** and accepts or rejects it per body.

## Flagged ambiguities

- "query" was the LIDO name for an iteration; retired (Anka, 2026-10-23: "never use query, uniformly use iteration").
- "local-global", "local frame", "fusion" are properties of one optimizer family, not of the solver (Anka, 2026-10-23:
  "要尽可能抽象，谁说就一定要是 local-global").
