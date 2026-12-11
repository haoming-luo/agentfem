# Thermal cylinder

Solve heat conduction through a thick cylinder, transfer the temperature field,
then solve plane-strain thermal stress. A 3D quarter-cylinder uses the standard
quadratic hexahedral mesh and two ordinary model Steps. The model is not P92.

```sh
agentfem check
agentfem run --name reference
agentfem-view outputs
```

The run checks temperature and unsmoothed radial/hoop stress against published
closed-form fields, each with a 1% relative L2 limit. The finest verified mesh
uses 16 radial and 64 angular cells. Results contain the ordinary deformation
and stress fields, solved temperature and physical stored-energy density
(`SENER`); the benchmark evidence is in `result.json` metadata. The separately
labelled algebraic work identity is not a thermal energy balance.

With both walls at the stress-free temperature, the exact stress is zero.
For this case the project reports absolute RMS errors in K and Pa instead
of dividing by a zero stress.

Source: Cardiff and Batistić,
[solids4foam hotCylinder](https://www.solids4foam.com/tutorials/more-tutorials/solid-mechanics/thermoelasticity/hotCylinder.html),
citing Timoshenko and Goodier (1970). This is comparison with analytical
formulas, not a newly executed solids4foam run. Temperature rise 100/0 K is
represented as 400/300 K with reference temperature 300 K. Radial faces are
traction free; axial displacement is restrained. See the repository's
`docs/internal/thermal_cylinder_protocol_20261129.md` for convergence evidence.
