# Temperature, creep and same-point life assessment

Run from this directory with an installed AgentFEM containing the 0.5.1 work:

```sh
agentfem check
agentfem run --name reference
```

A steady 400–450 K temperature gradient drives different local creep rates
in a restrained shear specimen. The software solves the heat field, advances
128 creep increments, records stress/strain/temperature at two integration
points, and assesses fatigue and creep damage over the shared 0.25–2 s interval.

The material and life curves are synthetic, chosen for an independent analytic
check. The example verifies the numerical workflow, not a P92 component's life.
It requires no external material files or project-level solver.

The numbered `outputs/` run contains:

- `results.xdmf` and its HDF data: final displacement, stress, creep and temperature;
- the standard result record: accepted same-point histories, damage values,
  independent reference errors, units and source identity;
- the normal run log and result seal.

Open `results.xdmf` with AgentFEM View or ParaView. This compact example exports
one final field frame; its 128-step material-point histories are retained in
the result record. Damage reference errors must each be below 5%, the same
gate used by the nonuniform thermal/life regression benchmark.

The model uses N–mm–MPa, seconds and kelvin. It is a one-way steady-temperature
handoff with zero thermal expansion. Changing the loading, material or life
curve requires an appropriate new reference; do not reuse these reference
numbers for another physical model.
