# Resident FP64 material trials

The explicit kernel binds one law or a disjoint partition of material points.
A partition shares the same kinematics and uses compact histories per region.
In the order supplied by the caller, the private plan accepts the following
observations without committing history.

| Operation | Result |
| --- | --- |
| `update(x, old, dt)` | Stress, trial history and one scalar acceptance flag |
| `update_points(x, old, dt)` | Same trial and a Boolean vector in global material point order |
| `tangent_action(x, old, dt, direction)` | Directional stress derivative and point mask |
| `energy(F, history)` | Stored energy per reference volume for finite-strain laws |
| `polar(F)` | Right polar factors and a scalar domain check |

Masks stay on the selected device. A false entry invalidates the whole
trial. The mask locates exceptional points for investigation. It does not
permit partial acceptance or silently invoke another provider. Keep the old
history fixed during linearization. The derivative acts point by point and
does not assemble a global tangent.

Small strain uses symmetric total tensor strain and Cauchy stress. Linear
elasticity uses the same law on the direction. Generalized Maxwell uses the
exact linear-ramp coefficient of each branch. Linear and tabulated J2 reuse
the existing radial return and compact tangent factors. The independent
impact notebook can evaluate these paths without UFL or DOLFINx.

Finite strain uses total F and first Piola stress P. The isotropic
compressible Neo-Hookean matrix has energy
`W = μ/2 (F:F − 3 − 2 log J) + λ/2 (log J)²`. The response is computed
from invariants directly. For diagnostics, six polar Newton steps on the
admitted positive principal stretches [0.5, 2] square the error coordinate
`(s−1)/(s+1)` six times, reducing its magnitude to at most `(1/3)^64` in
exact arithmetic. Orientation reversal and out-of-domain points are rejected.

## Two local damage choices

```python
from agentfem import constitutive as c

matrix = c.neo_hookean(young=100., poisson=.25, density=2.)
isotropic = c.matrix_damage(matrix=matrix, onset_energy=.3125, failure_energy=1.25)
reinforced = c.fiber_damage(matrix=matrix, directions=((1., 0., 0.),),
                            stiffness=(100.,), onset_energy=(.005,), failure_energy=(.05,))
```

Both choices use the same irreversible secant. For equivalent strain r,
modulus k and maximum m, the undamaged channel stores `k r²/2`.
Energy densities at initiation and complete dissipation are
`G0 = k r0²/2` and `Gf = k r0 rf/2`, in the model stress unit.
On `r0 < m < rf` the shared damage is
`d = rf (m−r0)/(m (rf−r0))`. Below initiation d is zero and from failure
onwards it is one. The remaining stored energy is `(1−d) k r²/2`.
Integrating `k m²/2 dd` gives cumulative dissipation
`Gf clip((m−r0)/(rf−r0), 0, 1)`. Unloading keeps the largest previous
damage. The trial derivative uses the frozen secant at equality with an
old peak, the intact branch at onset, and the inactive branch at full
failure. No differentiability is claimed across those switching surfaces.

- Matrix damage uses `k = μ`, `r = sqrt(2 W/μ)` and degrades all of P.
  Nonnegative Poisson ratio ensures λ and W are nonnegative. Compression,
  tension and shear all drive this model. Under simple shear r is absolute
  engineering shear, so the piecewise linear shear curve is an independent
  force and work control. The three scalar histories are
  `peak_equivalent_strain`, `damage` and `dissipated_energy`.
- Fiber damage adds independent tensile families to an intact matrix.
  A fixed unit reference direction a uses `r = max(0, (|F a|²−1)/2)`.
  At zero strain the family derivative uses the inactive branch.
  `peak_strain`, `damage` and `dissipated_energy` each have one column per
  family. A failed family no longer carries force. The matrix persists.

Neither local choice regularizes fracture by a length scale. Full failure
does not remove a cell or relax geometric admissibility. Mesh-objective
crack evolution, finite-strain plasticity and repair of invalid inputs
remain separate questions.

## First Piola tangent envelope

With minimum stretch l and `A = F^−T`, the intact action on H is
`μ H + λ (A:H) A + (μ−λ log J) A Hᵀ A`. From the spectral norm
`||A||₂ ≤ 1/l`, a two-sided Frobenius operator bound is
`B = μ + (3 |λ| + μ + |λ| max |log J|)/l²`. Each fiber adds at most
`k [min(r0, 1.5) + (1+2 min(rf, 1.5)) max(1, r0/(rf−r0))]` by bounding
the force and slope of its scalar envelope, including all unloading slopes.

For matrix damage define `C = μ (1 + 1/l²) + 3 λ/l²`. The scalar shape
function `w(s) = (s²−1)/2 − log s` has second derivative bounded by
`L = 1 + 1/l²`. Taking the trial point `s−w'(s)/L` between s and 1 gives
`w'(s)² ≤ 2 L w(s)` by the quadratic upper estimate and nonnegativity.
Summing principal contributions bounds the squared shape stress by twice
the shape energy times μL. The logarithmic volume part obeys the same
estimate with factor `3 λ/l²`. Weighted Cauchy–Schwarz therefore gives
`||P||² ≤ 2 W C` for intact P. During new damage the extra rank-one term
has norm `d'(r) ||P||²/(μ r) ≤ C rf/(rf−r0)`. Add this value to B for
the matrix-damage envelope. This bounds the tangent magnitude, including
softening. It does not certify stability of a full nonlinear trajectory.

Run `tests/test_resident_material_actions.py` alongside the resident
material, finite-strain and damage tests. The controls include frozen-history
direction differences, exact reversal work, rotated dilation, per-region
failure masks, lightweight notebook imports and optional CUDA Graph replay.
