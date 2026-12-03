# Straight elastic beam foundation

This experimental operator reuses AgentFEM's linear Step, PETSc solve,
reaction extraction and Result. It is the first part of thin-structure
milestone M3, not a completed shell or forming provider.

## Scope and conventions

`operators.timoshenko_beam_operator(trial, test, frame=..., rigidities=...)`
accepts continuous affine P1 line cells embedded in 3D. Its six global unknowns
are three translations followed by three infinitesimal rotations. Frame rows
are the tangent and two principal section axes, forming a right-handed
orthonormal basis. All cells must be parallel to the declared tangent.
Reversing mesh connectivity does not change the physical frame.

The explicit section stiffness order is `EA, GA1, GA2, GJ, EI1, EI2`.
`A1/A2` are effective shear areas, including the chosen shear correction;
`J` is the Saint-Venant torsion constant, not generally the polar area moment.
Consistent force/length units give force for the first three stiffnesses and
force times length squared for the last three. Rotations are radians.
Properties are positive constants. No material law or section factor is
inferred from a name.

Shear uses one-point integration; axial, bending and torsion use degree-two
quadrature. This is not a user-adjusted penalty. Higher order, discontinuous,
curved, finite-rotation, plastic, contact and shell combinations are not
admitted by this operator. The ordinary linear Model/Step now separates `U`
and `UR`, and emits local section forces `SF` and moments `SM`, with explicit
frame/component metadata. Rotations use radians; force/length units are
derived only when declared. A complete beginner beam provider remains a
subsequent usability gate. The same operator/Step additionally passes
six rotated, graded-mesh force/moment channels on two and four ranks;
support force/moment errors are below 1e-8, without counting ghost reactions
twice. This is bounded static evidence, not a scalability claim.

## Sources and independent references

Reviewed 2026-12-02:

- [Bleyer, Elastic 3D beam structures](https://bleyerj.github.io/comet-fenicsx/tours/beams/beams_3D/beams_3D.html):
  frame-based Timoshenko theory and selective shear quadrature. Used as a
  theory reference; no downloaded implementation is a runtime dependency.
- [Abaqus, Choosing a beam element](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEELMRefMap/simaelm-c-beamelem.htm):
  distinguishes shear-flexible theory from solid and thin-beam assumptions.
  This work does not claim a completed Abaqus execution or comparison.

Acceptance uses independently integrated constant-section beam equations, not
the numerical solution of another implementation. For a clamped beam of
length L, the endpoint force compliances are L/EA, L^3/(3 EI2)+L/GA1 and
L^3/(3 EI1)+L/GA2. Endpoint moment compliances are L/GJ, L/EI1 and L/EI2.
Linear stored energy equals half the final force-displacement work product.

## Fixed acceptance gates

`tests/test_timoshenko_beam.py` records response/reference/error in JUnit:

| Check | Criterion |
| --- | --- |
| Six endpoint force/moment channels, axial and rotated frames | Relative compliance error < 0.001 on 16 cells |
| Strain energy vs endpoint work product | Relative difference < 1e-10 |
| Six constant generalized-strain patches on graded, rotated mesh | Relative energy error < 1e-11 |
| Free element chain | Exactly six rigid modes at absolute eigenvalue threshold 1e-10; next eigenvalue > 1e-3 for declared normalized fixture |
| Infinitesimal rigid motion | Residual norm < 1e-11 |
| Normalized shear/bending stiffness ratios 10^2, 100^2, 1000^2 | 4/8/16-cell errors decrease by >3.8 each refinement; final error <0.0011 |
| Graded mesh, forward/reversed cells, existing Step/Result | Compliance error <0.0005; support force/moment absolute error <1e-10 |
| Invalid frame, nonpositive/NaN rigidity, DG/P2, misaligned cells | Reject before assembly |

The normalized stiffness ratios probe locking; they are not an assertion that
all real sections have those geometric slenderness ratios. A shell still
needs its own thickness, membrane-locking, distorted-grid and curved-shell
references. No shell capability is inferred from the beam tests.

## Reproduce

In the prepared numerical environment, run:

```sh
python -m pytest tests/test_timoshenko_beam.py -q --junitxml=beam-tests.xml -o junit_family=legacy
```

Development source runs may use `PYTHONPATH=src`. Installed acceptance must
instead import the built package from outside the checkout. This is a
verification foundation, not a new release requirement or separate installer.
