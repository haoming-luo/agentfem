# NAFEMS R0027 Test 7 assessment

Run `agentfem run --name baseline`. In `case.py`, the first step applies
internal pressure elastically; the second holds that pressure while the wall
creeps. Change the hold time to study redistribution. The steady analytical
stress is a comparison for the long hold, not a target for every time.
The result includes the accepted energy and dissipation histories. Open
`results.xdmf` in the run directory to see the last accepted displacement,
stress and creep strain. These are final fields, not a 207-frame movie.
The 8 degree-six elements appear as 288 linear display cells: each keeps
the value of its parent element. This does not refine the solve.

Reference: https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-creeptest7.htm

Axisymmetric small-strain cylinder, radii 100/200 mm, pressure 200 MPa,
E = 200000 MPa, nu = 0.3, Norton coefficient 3.125e-14 with MPa/hour conventions,
exponent 5, duration 1000 hours. Each stress component's relative L2 error
against the analytical steady solution must be below 0.005. Relative residual
must be <=2e-8 and integration error <=5e-4. The benchmark owns these gates.

This project uses eight radial elements, degree-six displacement and the
automatic full quadrature rule. The higher polynomial degree resolves this
fixture's nearly incompressible accumulated flow without relying on an
unstabilized reduced rule. The historical degree-two reduced benchmark
remains separately available for comparison; it is not this project's setup.

This compares an analytical reference documented by the commercial software;
it is not an executed Abaqus cross-run. The installed benchmark uses a 10 mm
plane-strain axial extent, rather than the official input's 25 mm extent.
