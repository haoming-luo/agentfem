# AgentFEM 0.5.1

**Verified high-temperature workflows. Reliable recovery. Less repeated work.**

0.5.1 connects material updates, thermal histories, creep and life calculations
through the existing Study/Model workflow. Projects describe the physics;
AgentFEM owns the numerical execution, accepted state and readable results.

## Highlights

- **Creep and relaxation:** independent constant-load, relaxation, thick-cylinder
  and thermal-sphere references, with spatial/time refinement and restart checks.
- **Materials:** tabulated isotropic J2 hardening and simultaneous creep;
  delayed creep activation preserves the physical clock.
- **Thermal feedback:** bounded serial 3D creep dissipation heating and
  reversible thermal work, with homogeneous material and constant thermal
  properties. Independent integral, ODE and diffusion references verify the route.
- **Life workflows:** accepted same-point stress and temperature histories feed
  fatigue counting, creep damage integration and interaction assessment.
- **Recovery and output:** failed factors are reset before retry, coupled
  participants must converge before acceptance, and interrupted solves retain
  coherent state. Standard output preserves history-component labels and reads
  legacy XDMF arrays without project-specific adapters.
- **Everyday use:** installation guidance preserves environment isolation;
  installation stops at readiness. Viewer Fit makes better use of the viewport.

## Performance

Thermal material batching, live expression reuse, accepted Newton-trial reuse
and solve-local linear preparation reduce repeated work without changing the
physical model or convergence gates. In the fixed thermal-creep benchmark,
512 and 8,000 cells show **19.78% and 5.79% lower median whole-solve time** with
the default backend. These are separate measured cases, not a universal speedup.

See [performance evidence](performance_evidence.md) for the complete paths,
backend policies, measurements and rejected experiments.

## Verification and examples

Start with `examples/norton_constant_load`, `examples/tabulated_j2`,
`examples/reversible_creep_heat` or `examples/thermal_creep_life`.
Each ordinary project uses the public workflow and standard results.

![Independent reversible-heat and nonuniform-field verification](assets/reversible_creep_heat_verification.png)

The [source register](reference/high_temperature_evidence.md) distinguishes
analytical references, published commercial results and experimental data.
Synthetic life curves verify the calculation workflow; material qualification
and P92 fitting remain separate. Regional/MPI two-way creep heat and a general
total thermomechanical energy ledger are future capability gates.

## Install and upgrade

Use the [installation guide](getting_started.md) and retain the existing environment's
compiled dependency channel. The release targets Python 3.11 and DOLFINx 0.11.
After installation or upgrade, check `agentfem --version` and `agentfem doctor`.
Run a project only when requested; existing results can be opened directly.

## Release evidence

[PR #204](https://github.com/haoming-luo/agentfem/pull/204) passed complete Linux,
MPI and macOS installed-wheel acceptance before merging. The publication
workflow tested the exact final distributions before upload. The
[final publication run](https://github.com/haoming-luo/agentfem/actions/runs/46732081108)
passed all checks, including the candidate-bound Linux/macOS audit. Version
0.5.1 is available on [PyPI](https://pypi.org/project/agentfem/0.5.1/).
See the [0.5.1 release page](https://github.com/haoming-luo/agentfem/releases/tag/v0.5.1)
for final artifacts and the [verification plan](release_051_verification_plan.md)
for the preserved scientific gates.
