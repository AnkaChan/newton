# NeIO port: context

Terms of the Neural Intrinsic Optimizer (NeIO) port. Decisions are in `decisions.md`.

## Language

**NeIO** (Neural Intrinsic Optimizer):
The name of everything in this port: solver, optimizers, package, files, documents.
_Avoid_: NIO, and every older project name of the networks (the one prior-work line on their origin is the only exception).

**SolverNeIO**:
The Newton solver of this port. It derives from `newton.SolverBase` directly and shares no code with `SolverNIO`. Its step structure follows `SolverVBD`.

**NeIO rigid**:
The learned optimizer of articulated rigid bodies. Features and update are in the body frame.

**NeIO deformable**:
The learned optimizer of particles (cloth and tets). Features and update are in the fitted local frame of each particle.

**Coupling**:
NeIO rigid and NeIO deformable in one implicit step, with rigid-soft contact and attachments.

**Iteration**:
One pass of the optimizers inside a physical step.
_Avoid_: query.

**Normalisation group**:
The set of nodes that share one gradient RMS, one step scale, and the pooled mean that the scale head reads. For bodies: one articulation (a free body is a single-body articulation). For particles: one deformable.
_Avoid_: world (a Newton world can hold many groups).

**Deformable**:
One connected piece of particles: a cloth piece or a tet body.
