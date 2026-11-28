# NAFEMS R0027 Test7 assessment

Run `agentfem run --name baseline`. This small project calls the existing
public cylinder benchmark and publishes its assessment as a standard result.
It does not duplicate a solver or currently export a field visualization.

Reference: https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-creeptest7.htm

Axisymmetric small-strain cylinder, radii100/200 mm, pressure200 MPa,
E200000 MPa, nu0.3, Norton coefficient3.125e-14 with MPa/hour conventions,
exponent5, duration1000 hours. Each stress component's relative L2 error
against the analytical steady solution must be below0.005. Relative residual
must be <=2e-8 and integration error <=5e-4. The benchmark owns these gates.

This project uses eight radial elements, degree-six displacement and the
automatic full quadrature rule. The higher polynomial degree resolves this
fixture's nearly incompressible accumulated flow without relying on an
unstabilized reduced rule. The historical degree-two reduced benchmark
remains separately available for comparison; it is not this project's setup.

This compares an analytical reference documented by the commercial software;
it is not an executed Abaqus cross-run. The installed benchmark uses a10 mm
plane-strain axial extent, rather than the official input's25 mm extent.
