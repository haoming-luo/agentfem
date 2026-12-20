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

At `fc67175d` the scan covered 559 Python files in `src/agentfem`. Of 60
with direct PETSc-family imports or vector access, 24 have imports at module
scope, 34 more import inside functions and two others access `petsc_vec`
without importing the package. 47 files directly call form or expression
compilation, 15 of them outside those 60. Counts overlap. Guarded probes
such as `platforms._numeric_runtime` are review sites, not unconditional
requirements. Indirect calls, plugins, dynamic imports and binary dependencies
must also be checked in the installed process.

| Part | Reuse | What still depends on the runtime |
| --- | --- | --- |
| Project, agent and viewer | Project files, CLI, run identity, inspect/verify, XDMF/H5 reader | Checking an arbitrary script cannot predict every dynamic form. Run evidence decides numerical support. |
| Mesh, fields, materials and BCs | DOLFINx mesh/space, Basix, UFL, isotropic laws, tagged loads and essential BCs | DOLFINx still uses MPI on one rank. Mixing spaces, cell transfers and custom expressions can require other kernels. |
| Linear elasticity | Same Study, Step, strain, stress and Mises definitions, equilibrium and work | `LinearSystemProblem.prepare` selects prepared sparse LU without PETSc. KSP, custom PETSc options, block/MPC and distributed algebra stay on PETSc. |
| Heat | Steady diffusion, capacity, previous temperature, loads, implicit Euler, probes and balance | A fixed step reuses one effective matrix. Changed operators must be rebuilt. A heat solve alone does not admit staggered thermal stress or creep heating. |
| Inelasticity, damage, fracture, nonlinear contact | Local updates, state laws and geometry algorithms can be tested separately | `mechanics`, `fracture`, `_hybrid_nonlinear` and contact rows still rely on PETSc matrices, lifting, ghost updates or nonlinear solves. |
| Explicit, shell and composite dynamics | Recurrences, stability calculations and local material kernels | Even a scheme with no linear solve can use PETSc vectors in mass assembly, forces or contact. Shell output can also require JIT. |
| Modes, buckling and harmonics | Physical inputs and result schema | Current implementations require PETSc; eigenproblems also call SLEPc. Do not silently substitute an eigensolver or a real-only frequency model. |

## Add one capability, not another platform API

1. Describe the physics once in a normal project. Change the material
   constants, mesh, tags and timestep in tests. Do not branch on the OS,
   hard-code a case name or require the user to pick a solver edition.
2. Start from the same operator factory and recovery expressions. Add missing
   **integrals** to [the pack builder](../../validation/portability/build_forms.py)
   and a space to [the catalogue](../../src/agentfem/backends/_compiled_forms.py).
   The builder deduplicates normalized signatures. Keep geometry, quadrature,
   component order and precision in the contract. A facet number is runtime
   data; a new weak form is not.
3. Reuse [prepared linear systems](../../src/agentfem/backends/_serial_linear.py).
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
