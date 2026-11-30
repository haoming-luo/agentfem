# Tabulated isotropic J2: predeclared admission

Recorded before implementation on 2026-11-30. This closes a reusable material
gap, not the whole HT-06 commercial cylinder comparison.

## References and scope

- [MOOSE radial-return isotropic plasticity](https://mooseframework.inl.gov/moose/source/materials/IsotropicPlasticityStressUpdate.html):
  trial stress, scalar consistency residual and hardening derivative; supports
  a supplied hardening function. Read 2026-11-30. No MOOSE solve is claimed.
- [Abaqus isotropic plasticity input](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECAERefMap/simacae-t-prpmechanicalplasticplasticisotropic.htm):
  yield stress against equivalent plastic strain. Read 2026-11-30. These are
  constitutive input conventions, not universal error tolerances.
- Existing `TabulatedIsotropicHardening` owns the validated monotone table,
  extrapolation choice and stored hardening integral. Reuse it unchanged.

Small-strain associative von Mises flow with constant elasticity and monotone
piecewise-linear isotropic hardening. No softening regularization, kinematic
hardening, finite strain or temperature-dependent plastic table is implied.
Keep the existing J2 state and global solver. Linear and tabulated materials
share the radial-return implementation, but retain different scientific
identities. The simultaneous creep composition consumes the same local update.

## Frozen local checks

Use E=210000 MPa, nu=0.3 and table (p,Y)=(0,200),(.002,240),(.01,280),
with constant and linear tail policies. For old equivalent strain p and trial
equivalent stress q, solve
`q - 3G*gamma - Y(p+gamma) = 0`, gamma>=0.
The implementation may solve the active linear segment exactly; the test oracle
uses independently bracketed scalar root finding. Check states before/after
both knots, nonzero old state, unloading/reloading, pure shear, hydrostatic
loading, and mixed symmetric directions. Repeat the same material in Pa.

- Root increment relative error <=1e-10 (absolute 1e-14).
- Returned yield residual / max(initial yield, q) <=1e-10 for plastic steps.
- Algorithmic tangent directional finite-difference error <=1e-6 away from
  knots, with a perturbation ladder to distinguish rounding and truncation.
- At a knot, the declared right branch is checked with a forward directional
  derivative; do not compare a nondifferentiable corner to a centered derivative.
- A two-point linear table with linear tail matches the existing linear model
  to relative 1e-11 / absolute 1e-12 on stress/state/tangent and energy channels.
- Nonnegative accumulated state and physical reference-yield dissipation;
  endpoint plastic work equals stored hardening change + reference-yield work
  + explicitly separate backward-Euler defect, normalized residual <=1e-10.

## Structural and composed gates

Use a homogeneous cube under prescribed axial strain with free transverse
contraction. Independent uniaxial equilibrium gives
`E*(epsilon - p) = Y(p)` for monotone plastic loading. Compare stress and p at
specified strain stations (including across table segments), relative <=1e-8,
absolute strain <=1e-12. Verify a load–unload–reload path and a mixed table/linear
region fixture only if admitted by the existing J2 region route.

For simultaneous Norton creep plus the tabulated law, compare an independent
coaxial scalar backward-Euler root to the full local tensor composition;
check the discrete tangent and a structural hold/reversal path. Keep its
current serial homogeneous boundary. No changes to loading, table values or
root tolerances may be used to hide a failed comparison.

Continuous and checkpoint-restored accepted paths must match at relative
1e-10 / absolute 1e-12 where dimensional scale permits. Reject a changed table
identity. Inject failure before acceptance and verify state/history rollback.
Exercise normal installed `model.step`, standard fields and material-point
history. A successful new material must not silently enter an old specialized
linear-only energy or explicit adapter path.

## First implementation gate

The first combined local run recorded 129 passes and two failures. One new
test reversed the existing `update_uniaxial(strain, material)` arguments. The
other exposed a returned equivalent strain a few ulps below a table knot:
the tangent selected the left segment although the documented knot convention
uses the right segment. The derivative now recognizes an eight-ulp neighborhood
immediately below the next knot, without moving committed strain or imposing
a dimensional strain tolerance. The forward-difference gate is unchanged.
`2026-11-30-tabulated-j2-local-first.xml` retains the failures.

The subsequent 90-test targeted gate covers independent roots, Pa/MPa scaling,
both extrapolation policies, tangents, three uniaxial structural strain
stations, simultaneous creep, cyclic restart and changed-table identity
rejection. The broader shared-J2/platform gate records 130 passes, including
the explicit composite-element adapter trial/commit/rollback path. These are
source-tree gates.

An isolated installed gate subsequently passed 131 tests. The ordinary example
ran outside the checkout, checked its uniaxial stress against the independent
263720930.23255816 Pa reference (relative error 7.91e-16), and published a
verifiable result. This run exposed missing unit labels in the shared J2
output route. The Step now propagates declared length/stress/force/energy
units, labels strain as dimensionless, and includes declared units in restart
identity. The generalized reaction has energy units because it is contracted
with the prescribed displacement, not the unit of the nodal RF field.

A second isolated wheel verifies that correction, including incompatible-unit
checkpoint rejection. Actual XDMF loading and Warp By Vector retain all cell
fields. Four installed unit/heat-life checks pass. Candidate hashes and the
normal-run seal are in `2026-11-30-tabulated-j2-candidate.json`.
The frozen source regression completed with 8,050 passes, 267 conditional skips,
zero failures and one expected reduced-integration warning (1,843.51 seconds).
Its source-diff identity matches the recorded candidate. The optional native,
multi-rank, rendering and specially gated scientific checks are not promoted
from their skipped status. No daily environment, PR or release is changed.

Two later-collected axisymmetric tests pass the same independent uniaxial
equilibrium gate on triangular and quadrilateral meridian meshes. The first
test version incorrectly assumed tensor order `(r,z,theta)`; the existing
`_axisymmetric.strain` contract is `(r,theta,z)`. Only the test component
selection was corrected, not the constitutive code or tolerance. Both runs
remain in `2026-11-30-tabulated-j2-axisymmetric*.xml`; they are not counted in
the earlier full-regression collection.
