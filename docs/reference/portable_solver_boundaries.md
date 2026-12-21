# Where AgentFEM needs PETSc

[Portable project plan](../portable_projects.md) · [Cross-platform checks](windows_native_feasibility.md)

The portable unit is an **operator and its diagnostics**, not a case. Changing
a mesh resolution, material constant, boundary tag or time increment does not
create a new solver. Changing a basis, geometry map or weak form can require
a new binary. Only the tested combinations have numerical evidence.

## Dependency map

Run `python validation/portability/audit_dependencies.py` from the repo.
Ordinary Python is enough. The JSON groups findings by file, line, scope
and reason. This is a source inventory, **not** a capability test.

At `f13513b9` on Track B, 57 of 562 Python modules reference PETSc-family
imports or vectors. Of the 562, 19 have module-level imports, 37 have
function-local imports, 31 access `petsc_vec`, and 43 directly request
code generation. Categories overlap. Guarded imports count; indirect calls
and binary dependencies still require installed checks. This snapshot
does not include Track A's eigensolver and explicit-vector work.

| Part | Reuse | What still depends on the runtime |
| --- | --- | --- |
| Project, agent and viewer | Project files, CLI, run identity, inspect/verify, XDMF/H5 reader | Checking an arbitrary script cannot predict every dynamic form. Run evidence decides numerical support. |
| Mesh, fields, materials and BCs | DOLFINx mesh/space, Basix, UFL, isotropic laws, tagged loads and essential BCs | DOLFINx still uses MPI on one rank. Mixing spaces, cell transfers and custom expressions can require other kernels. |
| Linear elasticity | Same Study, Step, strain, stress and Mises definitions, equilibrium and work | `LinearSystemProblem.prepare` selects prepared sparse LU without PETSc. KSP, custom PETSc options, block systems and distributed algebra stay on PETSc. |
| [Periodic constraints](https://github.com/haoming-luo/agentfem/blob/0902868d3e8973bd255d7fff7e1e60fad566d036/validation/portability/periodic_verification.py) | Match rectangular boundaries and eliminate slave degrees of freedom with the sparse transform `Tᵀ K T`. Recover reactions from the full residual. | Serial, real nodal Lagrange, one unit master per slave; essential values on independent nodes only. Nonmatching, chained and weighted constraints are not admitted here. |
| Heat | Steady diffusion, capacity, previous temperature, loads, implicit Euler, probes and balance | A fixed step reuses one effective matrix. Changed operators must be rebuilt. A heat solve alone does not admit staggered thermal stress or creep heating. |
| Nonlinear equilibrium | Same residual, prescribed values, tangent and `solvers.newton` policy | The variational problem uses SNES with PETSc or Newton plus sparse LU for matching installed integrals. SNES options are not translated silently. |
| Small-strain J2 | Same global Newton loop, material update, acceptance, rollback, reactions and output | The serial pack targets 3D Tet4 and Hex8, one isotropic law and degree-two quadrature. Other J2 combinations need separate evidence. |
| Creep and time-domain viscoelasticity | Shared equilibrium, material integration, physical time, reactions and energy | Hex8 stress hold with Norton or Arrhenius flow; Tet4 generalized Maxwell with WLF shift. Frequency-domain blocks still require PETSc. A [Q6 axisymmetric hold](https://github.com/haoming-luo/agentfem/blob/0902868d3e8973bd255d7fff7e1e60fad566d036/validation/portability/axisymmetric_verification.py) uses degree-12 quadrature and the default direct solver. A request for MUMPS still requires PETSc. |
| Finite-strain history | First Piola stress, consistent tangent, temperature path and committed state | Degree-one triangles and quadrilaterals, degree-two quadrature. Compare both full and interrupted runs with the original material file. |
| [Shell equilibrium](https://github.com/haoming-luo/agentfem/blob/7230550e5fed5a79ee87710173a9426eda3f52b3/validation/portability/shell_verification.py) | Five layers, motion, constitutive history, two faces, friction, tool control and checkpoint rollback | Flat initial geometry, P2/CR1 triangles or MITC4 quads, spatial surfaces. Profile tools and initially curved plastic shells still require PETSc. |
| Creep heat | Same temperature unknown, integration-point source, thermal balance and staggered acceptance | One homogeneous 3D solid, SI and kelvin. Reuse the serial heat factor only for fixed coefficients and time increment. Nonzero expansion requires a declared heat capacity basis. |
| Other inelasticity, damage, fracture, nonlinear contact | Local updates, state laws and geometry algorithms can be tested separately | Distributed, mixed and contact paths can still rely on PETSc matrices, lifting, ghost updates or nonlinear solves. |
| Explicit, shell and composite dynamics | Recurrences, stability calculations and local material kernels | Even a scheme with no linear solve can use PETSc vectors in mass assembly, forces or contact. Shell output can also require JIT. |
| Modes, buckling and harmonics | Physical inputs and result schema | On this B-only snapshot, these implementations require PETSc; eigenproblems also call SLEPc. Do not silently substitute an eigensolver or a real-only frequency model. |

## One nonlinear path, two linear algebra choices

Start with the [ordinary J2 project](https://github.com/haoming-luo/agentfem/blob/0ccb18f75458a2bc92bed707f938e70ed5b993be/validation/portability/j2.py).
The case sets the boundary conditions, yield law and load history. No platform
switch, compilation call or state-copying code belongs in the case.

- [Newton corrections](https://github.com/haoming-luo/agentfem/blob/dd33898ebd25c523cea2112fe18481948e24178a/src/agentfem/backends/_newton.py) enforce prescribed
  values before evaluating the residual. The serial solve corrects free rows
  only. Keep the original residual for support reactions. Rebuild a changing
  tangent; never reuse yesterday's factorization for a new plastic state.
- [The increment loop](https://github.com/haoming-luo/agentfem/blob/7230550e5fed5a79ee87710173a9426eda3f52b3/src/agentfem/kernel/_incremental_runtime.py) reuses
  a successful line-search evaluation. The material step owns acceptance:
  converge **and** satisfy the increment limit before committing. On rejection,
  restore the actual stress and tangent rather than computing them again at
  yield, where a second evaluation can give the unloading tangent.
- For a [single-field residual](https://github.com/haoming-luo/agentfem/blob/0ccb18f75458a2bc92bed707f938e70ed5b993be/validation/portability/reaction.py), the
  live field changes only on convergence. With `error_if_not_converged=False`,
  use `solve()` and read `last_solve_info`; `solve_result()` still refuses to
  turn an unsuccessful attempt into a completed result.
- The installed pack binds cell expressions by their UFL signature **and**
  ordered reference points. Check both the assembly and the diagnostics.
  An available matrix alone does not prove the strain, history or energy
  can be evaluated without a compiler.

## Material history is part of the result

Use [creep under load](https://github.com/haoming-luo/agentfem/blob/f6eb4599e7d14511c78c9e2df4c038da7465d652/validation/portability/creep.py) or
[relaxation and release](https://github.com/haoming-luo/agentfem/blob/f6eb4599e7d14511c78c9e2df4c038da7465d652/validation/portability/maxwell.py). The same
`model.step` solves both targets. In `metadata.step.equilibrium`, check
`algebra` and `forms` to identify the actual path. The material law and
boundary conditions stay in the project.

A failed increment must restore **one physical time**: displacement, material
history, the accepted stress and tangent, and any temperature, heat source
and energy records. Restart the trial at that state. Recomputing stress
before the rollback snapshot can change the tangent even if displacement
did not move. The [history checks](https://github.com/haoming-luo/agentfem/blob/3cb970927c55d5539d52a0bf62f9057c6e9efab0/validation/portability/history_verification.py)
deliberately fail after energy integration and exhaust the heat iterations,
then compare the retry with a clean path.

## Add one capability, not another platform API

1. Describe the physics once in a normal project. Change the material
   constants, mesh, tags and timestep in tests. Do not branch on the OS,
   hard-code a case name or require the user to pick a solver edition.
2. Start from the same operator factory and recovery expressions. Add missing
   **integrals** to [the pack builder](https://github.com/haoming-luo/agentfem/blob/f13513b9d4e0873e201866c8332b5779c4f6218b/validation/portability/build_forms.py)
   and a space to [the catalogue](https://github.com/haoming-luo/agentfem/blob/b4e9752f9ef7ba40f738c41ae5b9408b3e4e409a/src/agentfem/backends/_compiled_forms.py).
   The builder deduplicates normalized signatures. Keep geometry, quadrature,
   component order and precision in the contract. A facet number is runtime
   data; a new weak form is not.
3. Reuse [prepared linear systems](https://github.com/haoming-luo/agentfem/blob/b4e9752f9ef7ba40f738c41ae5b9408b3e4e409a/src/agentfem/backends/_serial_linear.py).
   For example, the same diffusion matrix contributes to steady heat and
   to `K + C/dt`; the transient step adds `C T_old/dt` to the loads. Reuse
   factors only while the operator stays fixed. Keep unmodified actions
   for reactions and energy. Avoid solver-specific branches in Step, Model
   or result monitors.
4. Check the installed CLI on a separate host without JIT. Pair every run
   with an installed PETSc reference, an independent physical check and a
   rejected request. Compare transferred fields, histories and metadata.
   Record package identity, limits and actual errors. Never expand the
   public support table based on catalogue membership alone.

Agent workflow: read `doctor --json` → `required.precompiled_forms.spaces`
on an installed serial target. A matching space is necessary but not
sufficient. If the exact form is missing (`AFM-FORM-UNSUPPORTED`), keep the
project unchanged and recommend a matching target. If the system is
singular (`AFM-SERIAL-SINGULAR`), inspect supports and disconnected pieces;
changing the platform does not repair the model.

The next high-value step is to validate additional **combinations** of
existing operators before expanding the pack. Examples: body and surface
loads on a bending solid; transient convection with a time-dependent heat
source. Keep the same numerical and failure checks. For new nonlinear
physics, isolate state update, tangent, linear solve and rollback separately.
