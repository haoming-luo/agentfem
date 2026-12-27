---
title: "AgentFEM 0.6.2 preview: custom PDEs and verifiable finite element models"
description: "Extend a finite element model in Python with UFL, verify coupled fields independently, and check optional GPU execution in AgentFEM."
---

# AgentFEM 0.6.2 preview · Custom equations. Verifiable fields.

AgentFEM is open-source finite element software for engineers and AI agents.
When a model needs a new equation, you can add the missing term in Python
and keep the existing solver, time stepping and result checks. The model
can run without an AI service.

![AgentFEM 0.6.2 preview: velocity streamlines over dimensionless pressure, from a native Windows finite element solution](assets/images/release062/AgentFEM-fields.png)

## How do I add a PDE without writing a solver?

Start with a built-in analysis when it fits. For a custom partial differential
equation (PDE), describe the terms integrated over the domain and boundaries
in the Unified Form Language (UFL). Those terms form the *weak form*.
AgentFEM handles assembly and solution. You specify the initial state,
boundary conditions and how to tell whether the answer is right.

With the candidate installed, ask for a recipe and its exact arguments:

```bash
agentfem capabilities --task "mixed transient" --json
agentfem capabilities --api problems.nonlinear_first_order_transient_run --json
```

| If you use… | The familiar concept | In AgentFEM |
| --- | --- | --- |
| [COMSOL Multiphysics](https://doc.comsol.com/6.3/doc/com.comsol.help.comsol/comsol_ref_equationbased.32.023.html) | Weak Form PDE and weak contributions | Write the contribution in UFL and combine it with named operators. |
| [FEniCSx](https://docs.fenicsproject.org/dolfinx/v0.11.0.post0/python/generated/dolfinx.fem.petsc.html) | A residual and a Jacobian | Keep the UFL residual, supply a tangent or let UFL differentiate it. |

These are modeling analogies, not file importers. See the
[working equations, constraints and restart examples](guide/ufl_adoption.md).

## How can an AI agent check a coupled model?

Ask it to state a reference and tolerance **for each field** before solving.
In a closed Stokes flow, reversing the pressure coupling left the velocity
error at 5.32 × 10⁻⁵. Pressure error rose from 0.000118 to 0.843, well above
the 0.00015 limit. Both solves converged.

![In the pressure sign control, velocity passes both times but pressure fails its independent absolute L2 error check](assets/images/release062/AgentFEM-checks.png)

[Inspect the control](guide/ufl_adoption.md#mixed-fields-pressure-references-and-fourth-order-equations)
or download the [nodal values](assets/images/release062/stokes.csv) and
[field errors and limits](assets/images/release062/stokes-errors.csv).
The CSV uses a dimensionless unit square. Velocity is sampled on the P2 nodes;
blank pressure entries are not P1 nodes. No zeros were filled in.

## Can I run the same model on Windows, Linux and macOS?

Yes, for supported operators. In the [installed comparison](https://github.com/haoming-luo/agentfem/actions/runs/52066670683)
each pair of systems agreed within 7.32 × 10⁻¹¹ across 334,246 values.
After restarting at step 37, all 64 remaining frames matched each
platform's continuous solution. Agreement tests portability; the reference
solution tests the physics.

[Native Windows](guide/ufl_adoption.md#adding-reviewed-weak-forms-on-windows)
can load reviewed additional operators without compiling them on the user's
machine. The first install added 32 kernels. The next reused all 32.
For unsupported forms, use a compatible builder or a JIT-capable environment.

## Which operations can use an NVIDIA GPU?

![One physical model, implicit sparse corrections, explicit device-resident steps and common result checks](assets/images/release062/AgentFEM-architecture.png)

Model steps default to `compute="auto"` in the candidate. A new profile
starts on CPU. Eligible requests can try CUDA on subsequent solves, record
local timings and check results before selecting a device for future runs.
Each request solves once. The device stays fixed during the solve. See the
[selection rules](internal/gpu_execution.md#learning-from-ordinary-solves)
for supported workloads and the meaning of `compute="cpu"` and `compute="gpu"`.

Check optional single-rank, double-precision paths on the intended machine.

```bash
agentfem capabilities --task GPU --json
agentfem doctor --gpu --json
```

Check the relevant entry in `execution.gpu_probes`. Supported explicit
solid steps can retain state on the device. J2 material updates and
[NVIDIA cuDSS](https://docs.nvidia.com/cuda/cudss/latest/index.html)
sparse solves can be selected independently. A sparse solve does not move
assembly or reaction checks to the GPU.

The [Tesla T4 comparison](internal/gpu_execution.md#nonlinear-step-on-a-tesla-t4)
checked loading, unloading and recovery after a rejected trial. All four
execution modes agreed within the numerical limits. On this small model
the CPU was faster.

Two larger [Linux T4 controls](internal/gpu_roadmap.md)
used the same 4,096-element mesh. Static tension took 6.32 s on CPU and
2.23 s with cuDSS. A separate 128-step axial wave took 1.64 s on CPU and
0.51 s with CUDA Graphs. These are warm medians of three runs per device,
from model creation through result return. They exclude first use and the
subsequent automatic choice. Native Windows CUDA remains unqualified.

## How do I resume a dynamic forming example?

The [explicit shell example](reference/plastic_shell_development.md#explicit-shell-dynamics)
in `examples/explicit_shell_press` uses a flat Q1 sheet and two spherical tools. The upper tool
presses, slides and lifts while the lower one stays fixed. Compare the last
200 increments with a restart at step 200. The tool and sheet share the
same physical clock. This is a dynamic release on one JIT-enabled CPU
rank. It does not establish a static springback angle.

## Stokes data and figures

**Reuse the figures:** [Field map](assets/images/release062/AgentFEM-fields.png) ·
[Verification table](assets/images/release062/AgentFEM-checks.png) ·
[Input and reference](https://github.com/haoming-luo/agentfem/blob/6100dd62/validation/portability/mixed_equations.py).
Source: AgentFEM 0.6.2 preview, commit `6100dd62`, Windows artifact
`pde-windows-2025`. Figures and table data: Apache-2.0.

To reproduce both figures offline, use NumPy and Matplotlib with the two
CSVs in the source distribution. No finite element solver is needed.

```bash
python tools/plot_release_062.py docs/assets/images/release062 figures
```
