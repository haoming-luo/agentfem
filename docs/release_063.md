---
title: "AgentFEM 0.6.3 · Engineering verification"
description: "Inspect a finite element model, change its inputs and check the resulting fields, reactions and histories against independent references."
---

# AgentFEM 0.6.3 · Engineering verification

An engineer and an AI agent can review the same model and check the same
result. The Python project shows the geometry, materials, restraints and
loads. The saved run pairs each checked quantity with its unit, reference
and acceptance criterion.

The [Cast3M verification library](https://github.com/haoming-luo/agentfem/tree/v0.6.3/validation/cast3m)
indexes 164 source inputs. Across 75 downloadable projects, the macOS and
Linux verification runs each passed 266 scientific checks. Open the
[worked examples](https://lab.haoming-luo.com/gallery/en.html) to inspect
the models and the quantities they measure.

## What can I model?

- **Solids and structures.** Solve for displacement and pressure together
  near incompressibility. Check directional stiffness in laminates and
  separate vibration modes by frequency band.
- **Sheet forming.** Use the experimental one-point director Q4 shell for
  a flat sheet with plastic layers and moving rigid tools. Follow rotation,
  friction and unloading on a single CPU process with the native extension.
- **Thermal analysis.** Check energy balance across thermal interfaces and
  compare cell-centred heat transfer with analytical fields.
- **Results.** Display a moving mesh while saving only velocity or stress.
  Each side of a joint keeps its own displacement.

## Run an independent check

Copy [the rotated heat project](https://github.com/haoming-luo/agentfem/tree/v0.6.3/validation/cast3m/equ_chaleur2D)
to a writable directory. With PETSc and Gmsh installed, run these commands
inside the copy:

```bash
agentfem check
agentfem run --run-id base --require-verified
agentfem run --run-id shifted --require-verified -- --delta 2.0
```

`--delta` sets the constant term in the temperature field. Changing it
from √1.5 to 2.0 raises every nodal temperature by about 0.775255 and
leaves the gradient unchanged. Now omit one term from the boundary condition:

```bash
agentfem run --run-id omitted --require-verified -- --omit-xy
```

The solver still converges. The independent field check detects the
missing term and the command returns exit code 3. An agent can use that
distinction to flag the model for review.

[Model verification guide](reference/solid_verification_extensions.md) ·
[Engineering inputs](guide/case_writing.md) · [Field output](guide/results.md)
