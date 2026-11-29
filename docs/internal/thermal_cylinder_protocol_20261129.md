# Solved nonuniform thermal-stress cylinder

Frozen protocol, 2026-11-29. Published analytical reference:
[solids4foam hotCylinder](https://www.solids4foam.com/tutorials/more-tutorials/solid-mechanics/thermoelasticity/hotCylinder.html),
prepared by Philip Cardiff and Ivan Batistić, citing Timoshenko and Goodier,
Theory of Elasticity (1970). The source page is cached separately; no commercial
solver execution or experimental comparison is claimed.

Quarter cylinder, ri=0.5 m, ro=0.7 m, unit axial extent, plane strain (uz=0),
radial faces traction free, symmetry on x=0 and y=0. E=200 GPa, nu=0.3,
alpha=1e-5/K. Heat first: k=1 W/(m K), Ti=400 K, To=300 K, insulated other
faces. Reference temperature=300 K: this shifts the source's 100/0 temperature
rise to physically positive Kelvin without changing radial/hoop stress.

Use existing mapped Hex27 geometry, Q2 heat/displacement spaces, standard
steady-heat then static-solid Steps, explicit thermal eigenstrain and the
existing stage temperature transfer. No new solver or element formulation.
Reference T=300+100 ln(ro/r)/ln(ro/ri). Compare unsmoothed radial and hoop
stress expressions to the published continuous analytical formulas. Axial
stress is not taken from the page's formula; its axial convention is not used
as an acceptance reference here.

Freeze radial/angular refinements (2,8), (4,16), (8,32): temperature relative
L2 normalized by the 100 K rise, and each stress relative L2 normalized by its
own exact field. Require decreasing errors and all final errors <1%. Use
quadrature degree 6 for metrics; independently re-evaluate degree 8 at the final
mesh with normalized error change <1e-4. No nodal extrapolation is used.

The ordinary project entry must run, publish a result and export readable
temperature/displacement/stress fields. Scope: steady one-way thermoelasticity;
this is not a creep or two-way dissipation-to-heat benchmark.

## Retained initial failure and resolution extension

The frozen (8,32) endpoint failed the radial-stress gate: 2.37915% versus 1%.
Temperature and hoop errors were 0.000265% and 0.108422%. Independent axis
checks gave radial errors 2.37915% at (8,64), 0.595397% at (16,32), and
0.595397% at (16,64). Doubling angular resolution did not explain the error;
doubling radial resolution reduced it by approximately four. This is the
expected quadratic-space derivative convergence on this field, not a
material-parameter discrepancy. The relative radial norm is stricter than
normalizing both stresses by the much larger hoop stress.

Retain the initial failed JUnit and add (16,64) to the refinement sequence,
with the same 1% threshold, same normalization and degree-8 metric cross-check.
No field smoothing, extrapolation, material change or tolerance relaxation.
