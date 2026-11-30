# Creep heat feedback

Run `agentfem run --name baseline` here with the supporting AgentFEM candidate
installed. Open the run's `results.xdmf` to inspect displacement, creep strain,
stress and solved temperature. The standard result also contains co-located
material histories and the heat ledger, in SI units.

The unit cube starts in elastic equilibrium under 100 MPa axial traction.
Its initial temperature is 400 K. A fraction 0.9 of the current creep work
becomes heat; increasing temperature accelerates the Arrhenius creep law.
All faces are insulated. No additional heat source or user time loop is used.

For this synthetic constant-stress fixture, the independent reference is

`integral(1/A(T), 400..T) = beta*sigma*t/(rho*c)`,

where `A(T)=0.001*exp(40000/R*(1/400-1/T)) / s`, `R=8.31446261815324`,
`rho*c=40000 J/(m³ K)` and `sigma=1e8 Pa`. At 2 s the reference temperature
is 404.83211976983273 K. The case requires temperature-rise error below 1%.
The development tests cross-check the integral with an independent ODE solver
and refine time. Parameters demonstrate the numerical route, not a P92 fit.

This fixture uses zero thermal expansion. The route is experimental, serial,
small-strain 3D with one pure-creep material and constant thermal properties. Add thermal
supports through ordinary `model.fix(temperature, ...)`, or explicit
`thermal_constraints` on the Step. For explicitly declared constant-stress heat
capacity and nonzero expansion, see `examples/reversible_creep_heat`; that case
keeps reversible thermal work separate from creep heating. Plastic hardening
energy is not included.

The same accepted increment owns both fields, material state and heat history.
Use `step.save_checkpoint(...)` / `step.load_checkpoint(...)` for a serial
joint restart. A failed trial is rolled back before the ordinary cutback;
checkpointing is distinct from final field output.
