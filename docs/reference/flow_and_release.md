# Linearized axial flow, wet modes and nonlinear release

These are serial formulation tools. The case still declares geometry, material,
supports, preload, observations and reference checks. The modal reductions use
the dense reference backend. No flow field or general-purpose CFD solver is
implied. Use a runtime that can assemble the supplied UFL operators.

## Axial flow on a flexible beam

Start from a physical modal study with a straight, connected, possibly
nonuniform line of Hermite beams. Set the first frame axis along the flow.
Use `operators.euler_bernoulli_beam_operator` and its consistent mass operator.
**Include the added mass per unit length once in the stationary mass**.
Remove axial and torsional motions, restrain rigid motion and retain complete
bending mode clusters.

```python
rest = model.step(target=q, K=K, M=M, modes=retained)
scan = dynamics.axial_flow_spectrum(
    rest, speeds=speeds, added_mass=fluid_line_mass)
bounds = scan.divergence_bracket(growth_floor=1e-10, frequency_tolerance=1e-5)
```

The projection integrates the transverse convective terms
`2 m_f V ∫ Nᵀ N' dx` and `m_f V² ∫ Nᵀ N'' dx` with cubic Hermite functions.
`scan.frequencies` uses cycles per time unit and the convention
`exp(i 2π f t)`. Negative imaginary frequency signals growth. The bracket
detects **nonoscillatory divergence**, not flutter, and raises if the sweep
does not bracket it. Columns are sorted at each speed, not tracked branches.
`scan.displacement[node, axis, mode]` contains stationary modes. The default
limit is 2048 free degrees of freedom before dense extraction.

## Acoustic harmonics and compliant walls

For a pressure field in positive-radius (r,z) coordinates,
`dynamics.fourier_pressure_operators(pressure, density=..., sound_speed=..., harmonic=n)`
returns gradient and compressibility operators for a positive integer harmonic
`p(r,z) cos(nθ)`. End walls have natural no-flux conditions. Both operators
use the angular integral π. For more general interfaces, provide a matrix
`B` mapping wall motion to pressure test functions:

```python
effective, recovery = dynamics.condense_massless_structure(K_shell, B, C_fluid)
basis = dynamics.solve_dense_modes(A_fluid, effective, modes=retained)
wall_motion = recovery @ basis.modes
```

This elimination solves `K_shell u = Bᵀ p`. It requires a uniquely
supported, conservative structure with **zero structural inertia**; it is not
a low-frequency approximation applied to a supplied structural mass.

For two concentric cylindrical shells, use a P1/Q1 annular meridian and
`dynamics.cylindrical_shell_modes`. Mesh radii must match the wetted faces:
inner midsurface plus half thickness and outer midsurface minus half thickness.

```python
wet = dynamics.cylindrical_shell_modes(
    pressure, inner=inner_wall, outer=outer_wall, density=rho,
    sound_speed=c, harmonic=n, ground_stiffness=(k_inner, k_outer),
    link_stiffness=k_link, modes=retained)
```

Each wall is a `dynamics.CylindricalShell(radius, thickness, young, poisson)`.
The Kirchhoff approximation suppresses axial motion and clamps both end
slopes. Each straight segment uses four Gauss points to integrate the
degree-six hoop energy of the cubic radial displacement exactly.
Ground and link springs act on both bottom translations, with
stiffness specified per harmonic coordinate. A wall node follows each
pressure edge node. `wet.displacement` uses inner then outer wall, bottom to
top, with radial and tangential components and, at interior nodes only,
negative radial slope. Scale both pressure and displacement by the **same**
factor. `wet.residuals` checks reconstructed acoustic equilibrium. The default
dense limit is 1024 pressure degrees of freedom and twice this for the shell.

## Release from a prescribed shape

For a fixed mass and a displacement-only residual `R(u)`, supply a live current
field and a residual operator with `role="residual"`. The new step starts at
local time zero. Include only the supports that remain fixed after release.

```python
step = time.nonlinear_newmark(
    u, mass=M, residual=R, constraints=retained_supports,
    dt=dt, steps=count, parameters=time.newmark())
step.run(history=[results.probe_history("tip", at=point, unit="m")])
```

The default velocity is zero. By default the initial acceleration solves
`M a₀ = −R(u₀)`. To override it, supply `initial_acceleration` as a same-space
function or interpolation callable, e.g. `lambda x: 0.*x[0]` for a scalar.
Prescribed initial acceleration may shift a sampled peak by one time step.
The corrector solves for acceleration using automatic differentiation at
`u_pred + β dt² a`. It reuses the existing implicit clock, accepted states,
history and rollback; a failed corrector leaves U/V/A at the last accepted
time. To pause and resume **in memory**, call `step.run(until_step=k)` and
then `step.run()` on the same object. Disk checkpoints are not supported:
U/V/A alone cannot identify the nonlinear residual and its frozen preload.
Time-varying supports, rate laws, changing inertia and history-variable
constitutive updates are outside this interface.

For a straight, axially restrained 1-D bar,
`dynamics.transverse_bar_residual(u, axial_rigidity=EA, initial_axial=ux)`
freezes the **gradient** of the axial equilibrium solution `ux`. It transfers
the initial tensile force without modifying reference coordinates. The
additional axial strain is `sqrt(1+u'²)−1`. A tip mass is an ordinary boundary
mass term; any additional free DOFs also need corresponding inertia.

Independent controls: `tests/test_flow_and_release.py` covers a rotated beam
with nonuniform spacing, pressure virtual work, grid refinement beyond one
cell, sensitivity to support and density, preload freezing, initial
acceleration, a deliberately rejected Newton trial and successful resume.
