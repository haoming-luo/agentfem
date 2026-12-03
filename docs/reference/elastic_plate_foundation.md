# Flat elastic plate foundation

`operators.reissner_mindlin_plate_operator` supplies an experimental bending
and transverse-shear contribution using existing UFL/PETSc assembly. It uses
scalar continuous P2 deflection and vector Crouzeix–Raviart CR1 section slopes
on affine triangles in a flat 2D domain. Integration is full, without an
adjustable penalty or reduced-integration hourglass parameter.

This is a flat-plate candidate for M3. It does not replace the existing fabric
shell work or establish curved-shell, membrane/bending coupling, plasticity,
finite rotation, drilling, thickness-offset contact or forming capability.

## Scientific contract

The mixed unknown is `(w, theta)`, with shear `grad(w)-theta` and curvature
`sym(grad(theta))`. `theta` contains section slopes; it is not a pair of
Cartesian axial rotation-vector components. Inputs are positive bending
rigidity D, positive shear rigidity S and isotropic Poisson ratio nu.
For a homogeneous section, D=E*t^3/[12*(1-nu^2)] and S=kappa*G*t. The caller
declares the physical section and shear correction. The operator does not
invent an effective material.

The curvature energy density is
`D/2 * ((1-nu)*inner(kappa,kappa) + nu*tr(kappa)^2)`; the shear contribution is
`S/2 * dot(gamma,gamma)`. Both enter the same linear solve.

## Sources and independent checks

Reviewed 2026-12-02:

- [Bleyer, P2/CR Reissner–Mindlin plate](https://comet-fenics.readthedocs.io/en/latest/demo/reissner_mindlin_crouzeix_raviart/reissner_mindlin_CR.html):
  interpolation candidate and clamped-square thin-limit reference. This is
  an experimental discretization reference, not a general stability proof.
- Campello, Pimenta and Wriggers (2003), *A triangular finite shell element
  based on a fully nonlinear shell formulation*, Computational Mechanics
  31, 505–518: bibliographic follow-up identified by that source; curved-shell
  derivation/verification has not been completed here.

The implementation is expressed from the energy above; no external solver
library is added. Tests are in `tests/test_reissner_mindlin_plate.py`.

Two distinct structural references are used:

1. **Clamped unit square, uniform load q=D.** Compare center deflection to
   the Kirchhoff thin-limit value 0.001265319087. E=1, nu=0.3, kappa=5/6;
   t=0.01/0.001/0.0001 and 8/16/32 subdivisions. Both uniform and smoothly
   distorted meshes retain fixed physical boundaries. Final relative error
   must be <2%; thin cases must reduce initial error by a factor >5.
   Finite-thickness shear contributes a real offset, so this is not an exact
   thick-plate reference. Observed worst final error: 0.784%.
2. **Hard simply supported unit square, q=D*sin(pi*x)*sin(pi*y).** Set w=0
   and tangential section slope=0; normal bending moment is natural zero.
   Solving the two Fourier equilibrium equations gives center deflection
   `1/(4*pi^4) + D/(2*pi^2*S)`, valid at finite thickness. Test
   t=0.2/0.05/0.001 on 8/16/32 subdivisions: final relative error <0.5%,
   reduction from first to final grid >8. Observed worst final error: 0.158%.
   Intermediate errors need not be monotonic: cancellation between shear and
   bending discretization errors is retained, not removed from the record.

Additional gates: rigid-motion energy <1e-15, constant-curvature energy
relative error <1e-11, exactly three free rigid modes on the normalized
distorted fixture, total stiffness work/force work relative difference <1e-7,
and invalid material/interpolation rejection before assembly. Tests store
every refinement error in JUnit. These tolerances were fixed before comparison.

```sh
python -m pytest tests/test_reissner_mindlin_plate.py -q --junitxml=plate-tests.xml -o junit_family=legacy
```

The standard Result now emits three-component `U=(0,0,w)`, section slopes
`SLOPE`, bending resultants `SM` and transverse shear `SQ`. Slopes retain their
CR space and visualize through explicitly named cell averages `SLOPE_CELL`.
The curved-shell reference has its own [foundation](elastic_shell_foundation.md)
with membrane locking and normal/rotation treatment. Passing a flat test
does not justify silently reusing this operator on an embedded curved mesh.
