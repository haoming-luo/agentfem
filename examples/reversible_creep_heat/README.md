# Reversible heat during creep relaxation

Run `agentfem run --name baseline` with the supporting candidate installed.
Open the run's `results.xdmf` to view displacement, stress, creep strain,
temperature and the two heat sources. The result includes same-point histories
and the accepted heat balance.

An insulated unit cube starts at 400 K under 100 MPa axial stress. Axial strain
then stays fixed while lateral surfaces remain free. Creep relaxes the stress;
temperature changes through both creep dissipation and reversible thermal work.
The fraction 0.9 applies only to creep dissipation. Reversible power is signed.

The ordinary material definition supplies thermal expansion and constant-stress
heat capacity. The Step explicitly selects that convention:

```python
coupling_options={"heat_capacity_basis": "constant_stress"}
```

For this uniform fixture, an independent two-state reference is

```
r = 0.001 * (sigma / 1e8)^3
Tdot = (0.9*sigma*r + alpha*E*T*r) / (C - E*alpha^2*T)
sigmadot = -E*(r + alpha*Tdot)
```

Here E=2e11 Pa, alpha=1e-5/K and volumetric C=4e6 J/(m³ K).
The case checks the whole accepted history over 2 s: stress error normalized
by 100 MPa and temperature error normalized by its actual excursion must each
stay below 1%. The 400 K background is not used to hide a temperature error.
Parameters are synthetic verification values, not a calibrated P92 material.

The current scope is serial homogeneous small-strain 3D pure creep with constant
thermal properties. The heat ledger includes both sources, sensible storage
and boundary outflow. The mechanical-only energy residual is not a total
thermodynamic balance when thermal strain changes. Standard joint checkpoints
preserve temperature, creep state and both heat channels together.
