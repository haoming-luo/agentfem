# Thermal creep benchmark protocol, 2026-11-29

Source: COMSOL 6.4 Thermally Induced Creep, reproducing Linkens, NAFEMS
Selected Benchmarks For Material Non-Linearity, volume 2 (1993).
https://doc.comsol.com/6.4/doc/com.comsol.help.models.nsm.thermally_induced_creep/thermally_induced_creep.html

Frozen input transcription: hollow sphere radii 200/500 mm, E=10000 MPa,
nu=0.25, internal pressure 30 MPa. Prescribed T=333*(1+100/r) K with r in mm.
Norton rate=3e-6*(sigma_eq/1MPa)^5.5*exp(-12500/T) per hour.
This is a prescribed-temperature constitutive benchmark, not a solved
heat-conduction problem. Do not add an unspecified thermal expansion law.

AgentFEM's Arrhenius coefficient is defined at a reference temperature:
for Tref=400 K use coefficient=3e-6*exp(-12500/400), activation_energy=12500*R,
and reference_stress=1 MPa. Directly supplying 3e-6 at 400 K would change
the rate by many orders of magnitude. Check material-point rates before FEM.

Final time 1e10 hours. Published displacement targets: 26.1 mm at inner wall,
4.22 mm at outer wall; equivalent stress 11.5/17.6/21.1 MPa at radii 205/350/495 mm.
These are the **NAFEMS reference column** reproduced by COMSOL, not values
from a commercial solve executed in this development batch. The COMSOL page
separately reports 26.0/4.20 mm and 11.4/17.6/21.1 MPa. The defining exponent
Q/R=12500 is retained exactly rather than substituting a rounded GUI value.
Proposed pre-run numerical gate: each final target <=2% relative error;
further spatial/time refinement changes each reported observable <=1%.
Account for source rounding. Gate must not be tuned after inspecting results.
Use logarithmic-time observations to resolve early redistribution; compare
against a finer run on shared times, not merely final values.

Implementation: `tools/thermal_creep_sphere_check.py` uses a quarter-meridian
axisymmetric mesh, elastic preload, prescribed temperature and the ordinary
public Step. A quarter-meridian represents the same spherical symmetry as
the published 10-degree sector; curved geometry approximation still requires
refinement. Keep this protocol separate from the executed acceptance report.

## Execution findings

The material-point Arrhenius transcription passes nine direct-rate checks.
Elastic preload agrees with the spherical analytical solution within 0.242%
in the tested mesh. Unstabilized Q2/degree-2 integration fails; Q2/degree-4 at
8 radial by 8 angular cells meets the displacement targets (26.1964/4.20046 mm).
The final 12-by-16 / 16-by-16 comparison and a tighter time integration run
passed the frozen endpoint gates. Maximum published-reference error is
0.2793%; spatial change is 0.1553%; temporal change is 0.00584%.
Raw quadrature data, source identity and hashes are retained in
`evidence/creep/2026-11-29-thermal-sphere-assessment.json` and its named inputs.
The earlier 8-to-16 radial refinement changed displacement by about 1.03%,
above the 1% gate; it was not accepted as converged. Refinement to 12-to-16
resolved that check without changing the gate.

Shared-time energy histories also differ by 0.07015% (elastic energy) and
0.01081% (dissipation) of their respective reference peaks. These are temporal
self-comparisons including linear interpolation error, not commercial
transient reference data. The published-reference comparison is for the
five endpoint observables above, with prescribed temperature.

Angular refinement from 16 to 24 cells at 16 radial cells also passed:
maximum observable change 0.2054% and maximum reference error 0.3076%.
The final material-update implementation reproduced the 16-by-16 result
within 1.35e-11 relatively. The extended assessment and input hashes are in
`evidence/creep/2026-11-29-thermal-sphere-final-assessment.json`.
