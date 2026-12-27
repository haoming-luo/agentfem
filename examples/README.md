# AgentFEM Examples

These examples are release-facing workflow references. They should show the
finite-element sequence clearly and avoid exposing low-level DOLFINx details
unless the example is intentionally advanced.

For a complete editable project, start with the loading history you need:

| Physical question | Project |
| --- | --- |
| What happens as a tool presses, slides and lifts off a thin sheet? | [Dynamic press](explicit_shell_press/README.md): two physical faces, friction, energy and restart. |
| How does a sheet move under three tools and spring back when they are removed? | [Draw and release](numisheet93_draw_bend/README.md): short run, resume and view five thickness layers. |
| What stress does a temperature gradient create? | [Hot cylinder](thermal_cylinder/README.md): heat conduction followed by restrained expansion. |
| How do stresses change under sustained pressure? | [Creep cylinder](nafems_creep_cylinder/README.md): elastic pressure preload followed by a timed hold. |

Edit the model and loading stages in `case.py`. Use the benchmark to check an
answer, not as the implementation of a new project.

- **Editable project**: open `case.py` beside `agentfem.toml`. For example,
  [constant traction](norton_constant_load/case.py) shows both the model and
  the independent creep law. Change the coefficient and predict the strain.
- **Independent reference**: preserve the documented inputs and comparison.
  A benchmark driver is a check, not an editable modeling template.
- **Advanced demonstration**: standalone scripts can expose algorithms and
  intermediate arrays. They need not publish an AgentFEM project result.

## Recommended Reading Order

1. `static_elasticity_2d.py`
   Beginner template. Demonstrates the preferred MVP path:
   `Study -> Model -> Field -> Material -> Regions -> Constraints/Loads ->
   model.step(...) -> AF-IR record -> solve -> XDMF`.

2. `transient_heat_2d.py`
   Intermediate template. Demonstrates first-order transient heat conduction
   with visible `C`, `K`, history, source, time stepper, and output.

3. `modal_cantilever_2d.py`
   Linear structural dynamics foundation. Demonstrates the public modal Study,
   Q2 bending discretization, strong-constraint elimination, distributed SLEPc
   modes, and structured natural-frequency and mode-shape output.

4. `wave_packet_plate_2d.py`
   Advanced explicit dynamics example. Demonstrates source amplitudes,
   central-difference integration, periodic projection, and absorbing boundary
   contributions.

5. `wave_packet_inclusion_2d.py`
   Advanced material-region example. Demonstrates a stiff circular inclusion,
   regional material assignment, explicit dynamics, periodic projection, and
   absorbing boundary handling.

6. `static_elasticity_surrogate_campaign.py`
   AI-native collection workflow. Demonstrates typed parameters, a
   reproducible design of experiments, fresh FEniCSx model construction per
   case, resumable execution records, a unit-aware scientific dataset, a
   failure-aware dataset gate, a transparent surrogate baseline, independent
   validation, and guarded high-fidelity fallback.

7. `campaign_from_json.py`
   Small declarative sweep. Parameters, sampling, outputs, and execution policy
   come from JSON; trusted scientific evaluation remains Python.

8. `material_models.py`
   Nonlinear-material scope example. Prints the maturity catalog and exercises
   a J2 uniaxial load path, power-law creep history, rainflow counting, and
   Miner damage.

9. `j2_plasticity_3d.py`
   Global path-dependent mechanics. Demonstrates quadrature-point state,
   analytical consistent tangent, automatic incrementation, rollback, and the
   standard progress stream.

10. `viscoelastic_relaxation_3d.py`
   Global linear viscoelasticity. Demonstrates a generalized-Maxwell
   ramp--hold path, exact committed quadrature state, equilibrium, standard
   fields, energy evidence, temperature-shift readiness and restart. The same
   provider is independently checked against the public Abaqus constant-load
   viscoelastic rod benchmark.

11. `viscoelastic_harmonic_3d.py`
   Direct frequency-domain viscoelasticity. Demonstrates the same
   generalized-Maxwell material in a harmonic Study, optional inertia, an
   exact real-block complex solve and standard phasor/result fields without a
   complex PETSc installation.

12. `thermal_stress_wall_2d.py`
   Power-plant-oriented sequential coupling. One thermoelastic material feeds
   implicit heat transfer and the equivalent thermal-expansion load of a
   plane-strain stress solve. `--output DIR --smoke` runs a small case;
   repeat with `--resume-heat` to reuse its accepted thermal checkpoint and
   recompute only mechanics. Field transfer, failure rollback and upstream
   checkpoint provenance use the ordinary public workflow.

13. `creep_hot_wall_assessment.py`
   Power-component screening route. Connects transient heat FEM, sequential
   thermoelastic stress, exact Kachanov--Rabotnov damage integration, and a
   modified-theta projection in one result manifest. Parameters are
   illustrative and the example clearly does not claim a global creep field.

14. `abaqus_c3d10h_periodic_cell/case.py`
   Advanced interoperability and finite-deformation reference. Imports a real
   Abaqus `C3D10H` mesh, preserves hybrid identity and node labels, eliminates 4,212 periodic
   `*EQUATION` constraints, solves a 3D Neo-Hookean load path, and writes
   scale-one deformed VTU/PNG evidence. Read the folder README for the source
   mapping, boundary semantics, numerical formulation, and result contract.

## Verified high-temperature projects

For the 0.5.1 development line, these folders are ordinary projects: enter the
folder, then use `agentfem check` and `agentfem run --name reference`.

| Project | What it demonstrates |
| --- | --- |
| `norton_constant_load` | Constant-stress structural creep and analytical strain |
| `norton_relaxation` | Restrained relaxation and continuous stress reference |
| `nafems_creep_cylinder` | Thick-cylinder creep against published reference quantities |
| `thermal_cylinder` | Solved temperature and thermal stress with analytical spatial comparison |
| `thermal_creep_hold` | Solved temperature handed to temperature-dependent creep |
| `thermal_creep_life` | Nonuniform temperature, accepted same-point histories and independently checked synthetic fatigue/creep damage |

Read the project README for its scope and output. The evidence-linked
[verification plan](../docs/release_051_verification_plan.md) separates numerical
verification from material-life qualification. None requires a project-owned
solver or changes to the installed core.

## Run individual scripts

From the `agentfem` directory:

```bash
python examples/static_elasticity_2d.py
python examples/modal_cantilever_2d.py
python examples/transient_heat_2d.py
python examples/static_elasticity_surrogate_campaign.py
python examples/campaign_from_json.py
python examples/material_models.py
python examples/j2_plasticity_3d.py
python examples/viscoelastic_relaxation_3d.py
python examples/viscoelastic_harmonic_3d.py
python examples/thermal_stress_wall_2d.py
python examples/creep_hot_wall_assessment.py
```

From the parent development directory:

```bash
python agentfem/examples/static_elasticity_2d.py
python agentfem/examples/transient_heat_2d.py
```

Outputs are written to `examples_output/*.xdmf` and can be opened in ParaView.
The static example also writes `static_elasticity_2d.afir.json`, an
experimental versioned record of the supported scientific model structure
before execution.
The campaign example writes per-case evidence, a compressed dataset, and a
portable NumPy surrogate artifact beneath
`examples_output/static_elasticity_surrogate_campaign/`.

## Style Rules

- Beginner examples should use `model.tree()`, `model.check()`, and
  model-owned steps when possible.
- Intermediate examples may show `operators` and `problems` directly when the
  algebraic system is the teaching point.
- Advanced examples may expose time-integration formulas, projections, and
  boundary-model internals, but should keep reusable operations in AgentFEM
  modules.

NUMISHEET ’93 steel draw-bend: [run the 70 mm forming and springback case](numisheet93_draw_bend/README.md).
