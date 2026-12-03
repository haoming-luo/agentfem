# Nonlinear shell development

The next gate reuses existing material updates, UFL assembly, PETSc solvers,
state transactions and Result publication. The two private candidates below
are separately verified before coupling; they do not add a public solver.

## Plastic section: fixed accepted history

`materials._history_section.integrate_section` takes engineering membrane
strains `(e11,e22,gamma12)` and curvatures `(k11,k22,2*k12)`. At every Gauss
thickness point it evaluates the existing three-dimensional material from
the same accepted history, solving all three transverse stresses to zero.
The algorithmic tangent is condensed by a Schur complement before thickness
integration. Trial histories are returned, never committed by evaluation.

Independent checks include elastic ABD matrices (including offset), plastic
directional tangent (relative error <2e-6), zero transverse stress, and
elastic-perfectly-plastic equibiaxial bending. For thickness t, curvature k,
yield stress Y, C=E/(1−nu), and a=Y/(C*k)<t/2, the exact moment per direction
is `Y*(t²/4−a²/3)`. Increasing Gauss points 5→11→31 must improve error and
reach <0.5%. Elastic unloading has stiffness `C*t³/12`; release to zero
moment leaves nonzero curvature without changing accepted plastic strain.
Failed local iterations and replay from copied accepted history are checked.
This is section-level springback, not a validated formed component.

## Finite rotation: objective elastic energy

`operators._finite_shell` uses an exponential rotation map with analytic
zero-angle limits, Green membrane strain and director curvature/shear on the
same affine P2/CR surface. Tests require rigid-rotation energy <1e-20 and
residual norm <1e-10 through 3 radians, superposed-rotation energy invariance,
zero-angle agreement with the linear shell, and directional tangent error
<1e-7. This is a total-rotation elastic candidate, not an incremental rotation
history implementation or an unrestricted finite-strain material law.

Further checks include prescribed cylindrical bending through 90 degrees
(8/16/32 distorted meshes, thickness 0.1/0.01, energy error <2% and reduction
>5×), a global rotated/stretch patch using the existing Newton solver, and
continuous-versus-checkpoint continuation of that elastic patch.
The continuation check also runs with two/four MPI ranks through the existing
incremental procedure and MUMPS solver.

An independently specified unit strip with thickness 0.02, E=100, nu=0 and
end moment `E*t³/12` is checked against the inextensible circular arc of unit
curvature. Transverse displacement and off-axis rotations are constrained to
select cylindrical bending. Both axial displacement and deflection remain
unknown. The 8/16 mesh comparison must improve and reach <2% combined tip
displacement/rotation error. This is an asymptotic thin-strip reference, not
an exact finite-thickness shell solution.

The default residual backtracking stalled on this slender moment-driven
path: a fixed 0.1 increment exhausted 50 iterations, and automatic stepping
then exhausted 100 accepted increments near factor 0.035. Full-step Newton
with the existing automatic cutback completed the same physical load and
passed the unchanged accuracy gate. This bounded benchmark sets that solver
option explicitly; no global solver default is changed.

The common portable checkpoint layer now distinguishes mixed subspaces and
block components at colocated coordinates. P2/CR shell fields passed four-rank
write and one/two-rank read checks. Arbitrary non-pointwise mixed children
remain rejected; this does not establish plastic integration-point recovery.

## Global acceptance still required

1. Match stress/strain configurations and work-conjugate resultants; do not
   attach a small-strain Cauchy update directly to Green strain by renaming it.
2. Integrate material points and director state into the existing accepted /
   trial lifecycle, including line search, cutback and collective MPI failure.
3. Verify nonlinear bending, loading/unloading and thickness convergence with
   independently specified geometry, loads, units and analytical/reference data.
4. Check checkpoint identity and continuous-versus-restarted accepted histories,
   reactions, energy and shape. Numerical rotation-chart limits must be explicit.
5. Only then admit two-sided thickness/offset contact with force, moment and
   work checks; two independent forming references remain the forming gate.

## Source register (reviewed 2026-12-03)

- [Simo and Taylor, plane-stress return mapping report](https://escholarship.org/uc/item/9919000n):
  consistent local linearization; motivates the plane-stress solve and tangent
  check, not a claim that the current shell is their finite-strain formulation.
- [Sandia LAMÉ plane-stress plasticity](https://www.sandia.gov/files/sierra/SM_LAME_5_24/main/models/plane_stress_rate_plasticity.html):
  transverse stress constraints and nonlinear local solution.
- [COMET rotation parametrization](https://bleyerj.github.io/comet-fenicsx/tours/beams/finite_rotation_nonlinear_beam/rotation_parametrization_description.html):
  rotation-vector exponential map and zero-angle behavior. Beam examples do
  not validate shell plasticity; the tests above are independent discriminators.
- [Abaqus shell section integration](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEKEYRefMap/simakey-r-shellsection.htm):
  integration choices and section points. This implementation explicitly uses
  Gauss integration; it does not silently inherit a Simpson default.

No external shell package is required. Scientific tests and their tolerances
are separate from CI status. P92 fitting remains paused.
