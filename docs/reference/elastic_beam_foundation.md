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

## Modal analysis and uniform axial buckling

Both straight beam theories use the same six global nodal components. With
`u = model.field(fields.vector_unknown(line, name="beam", dim=6))`, use
the existing modal study, constrain the supported DOFs, then supply the
matching operators:

```python
K = operators.euler_bernoulli_beam_operator(
    u.trial, u.test, frame=frame, rigidities=(E*A, G*J, E*I1, E*I2))
M = operators.euler_bernoulli_mass_operator(
    u.trial, u.test, frame=frame, line_density=rho*A, polar_inertia=rho*(I1+I2))
step = model.step(target=u, K=K, M=M, modes=2)
result = step.solve_result(output="modes.xdmf", strict_output=True)
```

The Euler–Bernoulli pair uses exact cubic Hermite bending, linear extension
and torsion, without transverse rotary inertia. Use work-equivalent nodal
forces and moments; the stored P1 field represents nodal values only. For
the shear-flexible stiffness above use `operators.timoshenko_mass_operator`
with `line_density=rho*A` and `rotary_inertias=(rho*(I1+I2), rho*I1, rho*I2)`
instead of `polar_inertia`. Modal XDMF stores translations and rotations
separately. In static results a single beam plus auxiliary stiffness (e.g.
foundation springs) retains the original section frame and rigidities;
use explicit section properties, not numerical scaling of a beam operator.

For a separate `studies.buckling_solid(dimension=3)` model with the same
beam stiffness and homogeneous perturbation supports, specify
`model.step(target=u, K=K, reference_axial_force=-1., reference_name="compression", modes=1)`.
The load factor multiplies the reference force (negative in compression).
Only a constant axial force, straight geometry and conservative loads are
covered; it is not an equilibrium or post-buckling solve.

For two **supported** components with one common node, set the exterior
supports but keep the joining point unconstrained in both modal steps.
`dynamics.ModalComponent.from_step(step, interface_point=marker, interface="fixed")`
uses the step's retained count; `interface="free"` releases the matching
end for the local modes and adds its static attachment. Use
`dynamics.solve_component_modes([part1, part2], modes=1)` to impose equal
traces. Match axes, units and point location explicitly. The serial dense
reduction defaults to at most 2048 free DOFs per extracted component.
Reported residuals refer to the reduced system. Check convergence with
retention and against the full-system solution; unsupported floating
components and distributed sparse reduction are not covered.

## Sources and independent references

- [Duke, Structural Element Stiffness, Mass, and Damping Matrices](https://people.duke.edu/~hpgavin/StructuralDynamics/StructuralElements.pdf):
  independent check on consistent mass terms.
- [TU Delft, Euler–Bernoulli beam](https://interactivetextbooks.citg.tudelft.nl/computational-modelling/structural_linear/euler_bernouilli.html):
  Hermite interpolation and bending stiffness.
- [Bleyer, Beam buckling](https://comet-fenics.readthedocs.io/en/latest/demo/beam_buckling/beam_buckling.html):
  geometric stiffness and the linear stability eigenproblem.
- [NASA, component mode synthesis](https://ntrs.nasa.gov/citations/19900013756):
  comparison of interface choices.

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
