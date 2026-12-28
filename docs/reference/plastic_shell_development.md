# Nonlinear shell development

## Barlat–Lian sheet plasticity

Use `constitutive.BarlatLianPlasticity` for an initially flat rolled
sheet under plane stress. The input ratios are tensile plastic width
strain divided by thickness strain. They are not stress ratios.
Supply the measured rolling-direction yield curve against equivalent
plastic strain in consistent stress units. The table starts at zero,
is linearly interpolated and holds its final stress on the plateau.

```python
import numpy as np
from agentfem import constitutive, materials, operators

# Illustrative inputs in MPa. Select m from the material description.
sheet = constitutive.BarlatLianPlasticity(
    young=206000., poisson=0.3, r0=1.79, r45=1.51, r90=2.27, exponent=6,
    plastic_strain=(0., .02, .1), yield_stress=(157., 222., 317.),
)
trial = sheet.plane_stress(np.array([[1.02, .005], [0., 1.01], [0., 0.]]))
unload = sheet.plane_stress(np.eye(3)[:, :2], state_old=trial.state_new)
```

Pass the two current tangent columns in material coordinates (3 × 2).
The returned third column enforces plane stress. The derivative maps
the six tangent entries to the six in-plane columns of first Piola
stress, both flattened by row. Only advance history after accepting
a step. Returning to the original dimensions after plastic flow can
generate reverse stress.

For an existing flat XY shell model, use the same material directly.
Omit the frame if the rolling direction is global X. A positive angle
rotates the reference rolling direction counterclockwise in degrees.

```python
model.material(sheet, orientation=materials.MaterialFrame.from_angle(30.))
shell = operators.plastic_shell(model, thickness=.78, layers=5)
```

The sheet can deform and rotate in space. Its reference frame is fixed.
Layer plastic history stays in material axes. Spatial stress and the
tangent are transformed back during assembly. A different orientation,
hardening table or exponent requires a new state. Curved reference
surfaces, spatially varying frames, plastic transverse shear and 3D
solid elements are outside this law's scope.

### Material update

For the [Barlat–Lian (1989) locus](https://doi.org/10.1016/0749-6419(89)90019-3)
let λ₁ and λ₂ be eigenvalues of the symmetric matrix with diagonal
(M₁₁, h M₂₂) and off-diagonal p M₁₂. Then
2 qᵐ = a (|λ₁|ᵐ + |λ₂|ᵐ) + (2 − a) |λ₁ − λ₂|ᵐ.
With uᵢ = rᵢ/(1+rᵢ), h = √(u₀/u₉₀) and a = 2 − 2√(u₀u₉₀).
The shear parameter p enforces the measured 45° plastic strain ratio
using associated flow. Even powers 6 and 8 allow a polynomial evaluation
without differentiating eigenvectors at equal stretches.

AgentFEM applies this locus to the in-plane elastic Mandel stress M
with logarithmic elasticity. The implicit local unknowns are three
components of M/E and the nonnegative plastic multiplier increment.
The in-plane plastic map advances by exp(Δγ ∂q/∂M) Fp, with the thickness
chosen for unit plastic volume. The native Newton line search keeps the
same end deformation and differentiates the converged residual. A rejected
point is retried with the same law via an independent inverse-metric
solve. Failure rejects the trial collectively. No substep or material
switch is hidden in the update. A converged endpoint still needs a
load-step sensitivity check for path-dependent problems.

## Translating 3D rigid tools

Start with the installed project in `examples/spatial_shell_press`.
Use `interactions.ContactProperty.shell_surface` for a 3D tool and
`interactions.ShellContact.tool` for a 2D profile. Declare different contact
pairs on the same blank as separate model boundaries. Each name owns its
history. The top face lies at +t/2 along the rotated director, the bottom
face at −t/2. Give the actual tool geometry without a second thickness offset.

```python
from agentfem import amplitudes, boundary_models as bm, interactions

contact = interactions.ContactProperty(
    normal=bm.frictionless_penalty_contact_law(100000.),
    friction=bm.penalty_coulomb_friction_law(0.12, 500.),
)
zero = amplitudes.constant(0.)
z = amplitudes.tabular([0., 1., 2.], [0., -4., 0.])
model.add_boundary_model(contact.shell_surface(
    tool, name="punch", side="top", rim="leave", translation=(zero, zero, z),
))
```

Here `tool` is an oriented `bm.triangulated_rigid_surface` with normals
pointing into admissible space. For smooth analytical planes, cylinders,
spheres and rings (`bm.rigid_torus`), omit `rim`. With open triangle tools,
`leave` excludes projections onto the free rim. Use `reject` to diagnose
rim contact. An interior projection with two distinct nearest points is
ambiguous. The preflight and fixed steps reject it. During an automatic
step a rejected trial can be retried at a smaller increment. Persistent
ambiguity still fails when the cutback limit is reached. Restrict
the sheet side with `region=mesh.cell_region(...)` on the same mesh.

Inspect `step.contact_preflight()` before solving. It reports physical offset,
minimum sampled gap and position, initial interference, excluded samples and
reference area convention per pair. Negative gaps mean penetration.
Initial interference fails by default. For intentional seating set
`initial_penetration_limit` in the model length unit. Check the extents and
units of imported tools separately. The code cannot infer a unit mismatch.

When all samples are open, `free_translation_axes` lists directions with
no prescribed displacement. This screen does not certify stability. A
first-increment warning uses the current normals and a stationary sheet,
not a predicted contact time. Use `steps.at(..., 1.)` for prescribed stage
fractions or reduce the initial fraction of `steps.automatic`. Model any
seating or supports physically. Free flight needs inertia.

If a Hill return fails its convergence test, the implicit shell restores
the accepted state before an automatic cutback. Fixed steps and exhausted
retries stop with `AF-SHELL-MATERIAL-RETURN`. Inspect `error.details` in
`execution.json` for the last accepted time, attempted time and increment,
and each failing rank's first point. Local cell and original input cell
indices start at zero; in-plane and thickness points start at one. The
replay gradient and trial stress describe a rejected iterate, **not** a
physical solution. Invalid state and unrelated PETSc errors do not
authorize a cutback. The solver never inserts material substeps.

Check `models.step_capability(model, target=shell, options=...)` before
choosing dynamics. `AFM-SHELL-EXPLICIT-SCOPE` identifies an unsupported
combination or missing input. Static equilibrium is not a substitute for a
prescribed dynamic process. See [explicit shell dynamics](#explicit-shell-dynamics).

The tool schedule uses cumulative shell time independently of Step load
amplitude. Land on every reversal by splitting the stages at the turning
points. A moving tool can release, slide and re-engage. To remove tools and
relax their last tractions instead, freeze each `step.frozen_contact_load(name)`
before advancing, disable inherited tool boundaries in a new stage and ramp
the frozen loads to zero. The two processes have different load paths.

`step.contact_resultant(name, about=...)` gives force on the sheet and moment
about the given point. Reverse both signs for the reaction on the tool.
Spatial measure is the active reference midsurface area. The legacy profile
measure remains its integration area. `step.contact_work(name)` integrates
force against tool travel by the trapezoidal rule. `step.contact_samples(name)`
returns copies. Its traction and friction act on the sheet. In the common
contact-point export, `surface_friction_tractions` acts on the rigid body.
Pressures are penalty forces per reference area. They are not a recovered
Cauchy stress.

Use `frames.with_tools(step, directory, result=result)` with
`results.AcceptedFields.shell_series` to write the initial pose and accepted
increments. A normal Python interruption preserves the partial XDMF index
and accepted tool rows. Save restart data separately with `shell.save`.
Require matching mesh order, pairs, material, section, motion, path identity
and one rank. Create the receiving step after loading.

The current implementation covers a flat initial XY sheet, finite rotation,
implicit quasi-static loading and one process. By default the contact
offset follows the director at a fixed nominal half-thickness. Use
`thickness_mode="isochoric"` on **all** spatial tool pairs for a nearly
incompressible sheet. With current midsurface position x and unit director
d, the sampled faces are x ± t₀ d/(2J), J = |x,X × x,Y| on a flat XY chart.
The variation of J contributes to virtual work, the Newton derivative,
and the load retained for release. Forces remain per reference area.
The preflight offset is the signed nominal offset. Mode changes invalidate
contact restart. The profile contact path remains unchanged.

This local contact approximation ignores elastic volume change and the
difference between director and normal. Layer spacing for the section
kinematics still uses reference coordinates. It does not impose a constraint
on material volume or resolve transverse compression. Tool spin, shell
self-contact, surface smoothing and a curved starting blank remain out of
scope. Use small enough increments to resolve contact events. Endpoint
projection does not perform continuous collision detection.

### Driving one tool by force

Use the same property and replace the translation argument on a single
tool. The target is the total force **on the sheet** projected along
the tool axis, including friction. The following values are for a flat
2 mm² patch between equal normal penalties of 1000 N/mm³.

```python
contact = interactions.ContactProperty(normal=bm.frictionless_penalty_contact_law(1000.))
drive = interactions.ForceControlledTranslation(
    direction=(0., 0., -1.), target=10., travel_bounds=(0., .05),
    initial_travel=.007, force_atol=1.e-8,
)
model.add_boundary_model(contact.shell_surface(
    plane, name="holder", side="top", force_control=drive,
))
```

With fixed increments the solver brackets tool force outside the sheet solve.
Physical initial travel is zero. The initial guess seeds equilibrium. Choose bounds on one
monotone branch and a strictly positive target at each solved time.
A tabulated target follows cumulative shell time. Read the accepted
travel in model length units from `step.tool_travel`. For the flat patch
above, the penetration is .005 mm per face at 10 N and travel is .01 mm.
Use a fresh model and the specified patch stiffness for that calculation.
A target of zero cannot determine the position of a separated tool.
For elastic release, use the frozen-load procedure above.

### Press with a force-controlled holder

With automatic increments, solve **one force-controlled translation**
together with the sheet. Other tools can translate on their own
prescribed paths or remain stationary. A rounded rectangular punch and
a die opening can share the same contact property.

```python
punch = bm.RoundedPrism(center=(0, 0, .39), size=(70, 70), normal_z=-1,
                        corner_radius=10., edge_radius=8.)
die = bm.RoundedPrism(center=(0, 0, -.39), size=(74, 74), normal_z=1,
                      corner_radius=12., edge_radius=5., aperture=True)
```

The centre Z is the flat working face. The plan dimensions are full
wall-to-wall widths. The body extends away from its outward end normal.
The aperture flag reverses the planar occupancy. Choose an edge radius
smaller than the punch corner radius. Zero denotes a sharp rim. A tie between nearest walls in
empty space has no traction. An ambiguous loaded projection is rejected.

Use one MPI rank and default linear settings. The joint Newton corrector
uses direct sparse LU with two right-hand sides and backtracking. Both
the absolute sheet residual and the absolute tool-force error must pass.
The SNES relative tolerance does not waive either test. Trial stretches
outside ±0.012 in incremental log strain trigger backtracking or a
smaller increment. This bound protects layer integration and does not
clip accepted strains. Provide a seating guess that establishes contact.
A disconnected punch with zero contact stiffness cannot determine its
position from force alone.

See the [square cup example](https://github.com/haoming-luo/agentfem/tree/feat/055-spatial-shell-contact/examples/numisheet93_square_cup).
For several stages record each into a fresh directory with its own
`frames.with_tools(step, directory, result=result, prefix="seat_")`.
The prefix keeps the definitions and load histories distinct in the
published result. The XDMF series still spans the full accepted path.

## Explicit shell dynamics

### One-point director Q4 (experimental)

Use [the cantilever example](https://github.com/haoming-luo/agentfem/blob/main/examples/director_shell_bending.py)
for an independent first-period check. Choose the element explicitly:
one **in-plane** point, with independent history at every thickness point.
This is a separate formulation, not a backend switch for MITC4 or an S4R replica.

```python
# On an explicit shell study, assign an isotropic table (all Hill ratios 1).
sheet = operators.director_shell(model, thickness=t, layers=7, hourglass=hg)
# Apply homogeneous supports to sheet.displacement and sheet.rotation.
# For tools, add ContactProperty.shell_surface(..., side=..., rim="leave").
step = model.step(target=sheet, density=rho, dt=dt, steps=n)
step.solve(until=n // 2, workers=4)
step.save(checkpoint, path_identity="press-v1")  # a nonempty string

# In a fresh process, repeat the model and contact definitions above.
step = model.step(target=sheet, density=rho, dt=dt, steps=n)
step.load(checkpoint, path_identity="press-v1")
energy, tools = step.diagnostics()  # valid immediately after load
print(step.summary()["physical_mass"], energy["kinetic"])
step.solve(workers=4)
```

For a final XDMF frame, pass `output="final.xdmf"` to the resumed
`model.step` and replace the last line with
`result = step.solve_result(section_fields={"equivalent_plastic_strain": [1, 7]}, strict_output=True)`.
This writes displacement and the two outer layers at the final accepted
time. For intermediate frames use `results.AcceptedFields.shell_series`.

- One rank, flat XY, convex Q1 quads, native shell extension. No silent
  fallback. A free blank needs no supports. Each declared support must
  select at least one degree of freedom. Use a positive dimensionless hourglass coefficient and check
  artificial energy and mesh sensitivity. For both explicit shell formulations, pass a translation triple, a mixed
  velocity field or a pure function as `initial_velocity`. A function receives
  reference coordinates shaped `(3, n)` and returns `(translation, angular_velocity)`
  in length/time and radians/time. Each rate is a triple or a `(3, n)` array.
  The two fields may have different interpolation sites. Rotations describe supports and initial rates;
  the evolved variable is a unit director without a drilling degree of freedom.
- The incremental corotational plane-stress J2 return solves one scalar
  consistency equation. It uses the supplied isotropic table, with a plateau
  beyond its last entry. This is **not** the logarithmic material history.
  Section lever arms use the nominal thickness divided by area stretch.
  Edge shear and stabilization remove the five spurious zero-energy modes
  without penalizing a quadratic Kirchhoff twist to first order.
- Translating triangle tools use nodal normal contact and an offset friction
  couple. Each node carries its own spring. At first touch only the closed
  fraction slides. Separation releases stored tangential energy. A moving
  tool beyond the search band cannot load an initially resting blank;
  this certificate expires on first possible interaction. No self-contact.
- Contact area, mass and rotary inertia use the same integrated Q4 nodal
  weights. For area A and adjacent edge cross product Jᵢ at corner i,
  the reference area carried by that node is (2A + Jᵢ)/12. It reduces
  to A/4 on a parallelogram. Uniform pressure on a trapezoid acts at
  its area centroid. The stability estimate accounts for the lightest
  corner. Rebuild earlier experimental equal-share runs from the start;
  do not reuse a checkpoint across these discretizations.
- Contact uses the nominal thickness or an explicit isochoric update.
  With nominal thickness only, `contact_thickness_limit="facet"` caps the
  diameter by adjacent cell widths (vertex to opposite segment). It leaves
  the section, density and inertia unchanged. This local bound does not
  implement a perimeter shift or another solver's automatic reduction.
- Check `step.summary()["hardening"]` against the material data. It counts
  accepted section points and cells beyond the last tabulated plastic
  strain. The yield stress then stays constant. This is not a damage
  criterion. Compare a local stretch over the same material edges, not
  just the whole perimeter. The minimum and maximum contact thickness
  in the summary describe the initial envelope, not an evolving field.
- Inspect `step.summary()` for the initial stability estimate. Contact
  penalties, time step and mesh matter independently. Mass scaling is off
  unless `mass_target_dt` is set. Verify both mass and rotary factors, rerun
  at a smaller step with the same mass, then compare to unscaled dynamics.
  A small final displacement difference need not mean similar forces.
- Use `step.solve(accepted=observe, every=k)` to sample an absolute interval
  and the requested endpoint. Here the callback and `frames.with_tools`
  receive the **step**. Save U and selected equivalent plastic strains;
  point 1 is the bottom. The restart also carries forces, directors, rates,
  all section stresses and contact history. For the discrete work balance,
  compare the change of kinetic energy minus kinetic correction plus
  projection loss against external minus internal work. Plastic work is
  integrated along the piecewise-linear yield table, including any plateau.
  It is part of internal work, not a separate energy source.

#### When one in-plane point misses bending

A linear strain through the **width** of a strip can vanish at its
centre. Adding section points through the thickness does not resolve it.
For initially flat, convex Q4s use
`membrane_stabilization="enhanced"` on `operators.director_shell` to
derive the in-plane response from the elastic plane-stress law and
reference shape. The default `"uniform"` keeps the original scalar
stabilization and its checkpoint identity.

- At setup, integrate the two non-affine displacements and four
  zero-mean enhanced gradients at 2×2 points and eliminate the latter
  locally. For a rectangle of sides L, H, thickness t and alternating
  corner sum h, the linear energy is
  `E L H t [(h_x/L)² + (h_y/H)²] / 24`. The constitutive update is still
  one point per layer. No extra dynamic degrees of freedom are introduced.
- The material directions follow the surface polar rotation. Include the
  rotation derivative in virtual work. In each eigenmode the baseline
  stiffness is the lesser of the condensed stiffness and the uniform
  hourglass stiffness. `membrane_floor_clipped_cells` counts cells for
  which the uniform value would make at least one mode too stiff.
- For excess stiffness C above the baseline, set `g = hᵀ C h` in the
  transported frame. Use energy `g/2` up to
  `B = 2(1−ν) V σ_last² / E`, then `sqrt(g B) − B/2`. This keeps
  the energy and its gradient continuous. B follows from the maximum
  plane-stress compliance norm at the table plateau; it caps the added
  modal force, **not** the section stress. This is recoverable
  stabilization, not an additional plastic work term. Monitor hourglass
  energy, edge stretch and sensitivity to mesh and time step.

For a separate, **mesh-dependent** contact discretization choose
`contact_thickness_limit="dual"` with `thickness_mode="fixed_nominal"`.
Join edge midpoints to the Q4 centre. The contact diameter is at most the
shortest corner-to-opposite-subfacet distance across adjacent cells
(half a side on a square). A finer mesh therefore changes the collision
envelope. Do not use this limit as a material thickness or interpret such
a refinement as fixed-thickness convergence. Neither limiter moves the
perimeter or reproduces a vendor's proprietary contact algorithm.

Background: [incompatible modes](https://docs.software.vt.edu/abaqusv2025/English/SIMACAETHERefMap/simathe-c-incompatible.htm),
[section control and plastic bending](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEELMRefMap/simaelm-c-sectioncontrol.htm),
[general contact thickness and perimeters](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEITNRefMap/simaitn-c-contactcontrolsassign.htm).

#### Independent checks for the one-point element

| Quantity | Check |
| --- | --- |
| In-plane bending | Compare energy and end moment on rectangles in both directions, rotate reference axes under stretch, check virtual work before and after saturation and reject a conflicting restart. |
| Bending and twist | Impose quadratic deflection on a skew patch. Compare edge couples to the analytical moment tensor. A rigid rotation leaves six free modes. |
| Stress and plastic work | Compare every layer through reversal to a 3-D radial return with an outer solve for zero normal stress. Check a free square against the analytical energy at maximum stretch and first elastic unloading. |
| Time integration | Check cantilever period and oblique director oscillation. Compare the estimated initial step against the largest eigenvalue of the differentiated residual on a slender cell. |
| Contact | Check sticking, Coulomb sliding, moment arms, release and recontact. Compare a faceted cylinder to its analytical limit and a skew blank between saddle tools to resolved corner forces. |
| Failure and restart | Reject folded corners and excessive penetration. Change worker count after a save and compare every accepted field and history. |

For an installed build, run the example outside the source tree and check
the result manifest. A one-rank arm64 installation with seven layers
gave 8.75707 ms versus 8.75457 ms in the slender-beam limit (0.029%
difference, gate 1%). This measures elastic bending, not forming accuracy.
The contact tests above use synthetic surfaces and require no private inputs.
On a real part, report tool-force histories, work and layer fields at
unchanged physical mass before drawing conclusions about mass scaling.

### MITC4 with physical face quadrature

Run the editable `examples/explicit_shell_press` project with
the same plastic section, physical faces and friction law as a static
model. Specify density in consistent units. Tool translations use elapsed
time; the amplitude of a registered sheet load uses the step fraction.

```python
study = studies.dynamic_solid(dimension=3, assumption="shell", method="explicit")
# Build the model, sheet, supports and tools as in the example.
step = model.step(target=sheet, density=rho, dt=duration / steps, steps=steps)
step.solve(until=steps // 2)
step.save(path, path_identity=problem_id)
# On a fresh, identical step: step.load(path, path_identity=problem_id)
step.solve()
```

The step owns velocity, acceleration, force history and work. Save the
**step**, not only the section. Use the same input identity for restart.
An accepted callback receives the sheet and step fraction. The existing
`with_tools` recorder includes energy, forces **on the sheet**, moments
about the origin, active sample count, normal and tangential spring energy,
friction dissipation and release. Internal work includes
plastic work; external work includes contact on the sheet. Do not add
friction dissipation to that balance again. A released moving sheet is
not an equilibrated springback shape.

**Check contact at the time scale of the load.** The tool history stores
`max_penetration` at saved frame times. In the public press, peak die
penetration occurs between two such frames. Track the peak on every
accepted increment using the public samples. Exclude points outside the
active surface extent when a tool has a rim.

```python
peak = {}

def observe(sheet, fraction):
    for name in ("punch", "die"):
        points = step.contact_samples(name)
        gap = points["gap"][~points["outside"]]
        depth = max(0.0, -float(gap.min(initial=0.0)))
        if name not in peak or depth > peak[name][0]:
            peak[name] = (depth, sheet.accepted_increment)

step.solve(accepted=observe)  # start from a fresh step
```

For a resumed run, compare the two segments' maxima. The force histories
contain the increments accepted during each invocation.

Read one frame from a trusted, sealed output directory, even after moving
the entire run. The optional PyVista reader needs no solver:

```python
from agentfem import results

scene = results.read_shell_scene("outputs/001-press", frame=-1)
sheet = scene["sheet"]  # physical coordinates, not a second warp
tools = scene["surfaces"]  # current analytic geometry or vertices and facet IDs
print(scene["run_id"], scene["history"]["time"], scene["history"]["tools"])
```

For staged output pass the same `prefix` as `frames.with_tools`. Choose a
sheet frame recorded in that stage. The reader checks the manifest and
matches accepted times exactly. No tool force is inferred if the initial
record contains only a translation. The surface coordinates already
include that translation. History contains contact resultants and area,
not a reconstructed pressure field between saved samples.

Scope: one PETSc/JIT rank, flat Q1 blanks, fixed or isochoric offsets,
translating rigid tools, homogeneous supports. Leave zero, one or three
rotational axes free per node. Spatial rotations compose on the left;
the step stops at the rotation-vector branch cut. The lumped rotor uses
ρh³/12 per unit area, including a numerical drilling component whose
kinetic energy is reported separately. The initial time-step screen
includes all potential contact springs, not future geometric stiffening.
Check time refinement, energy, penetration and mesh sensitivity. There is
no self-contact, force-controlled die or automatic static handoff.

**Review the faces, not just the time step.** A contact patch confined
to the edge of an element can miss all nine default Q1 samples. For a
resolution check, set `quadrature_degree=8` (5 × 5) or `16` (9 × 9) on
`law.shell_surface(...)`. This changes the integration of contact force,
moment and work, not the material rule. Choose an integer from 4 to 32.
The default is 4. Other rules require Q1 and JIT. Compare reactions at the same travel
and check the mesh. Error need not decrease monotonically. No finite
rule guarantees detection between samples. Restart only with the same rule.

Use the default nominal gauge unless the physical model justifies the
constant-volume approximation `thickness_mode="isochoric"` on all tools.
The face follows the director at half the initial gauge divided by the
local area stretch. The area derivative contributes to membrane work.
This is a contact offset, not a measured thickness or a damage law.
The stability check then assembles the mass-normalized face derivative
Gram matrix at the current shape and bounds the frozen spring response.
It does not bound changes of normal, the offset's geometric stiffness
under existing traction or future distortion.

**Choose the clock first.** For rate-independent Hill48 or logarithmic J2,
use `dt="auto", duration=duration` instead of a step count. The initial
tangent and potential contact springs give a ceiling. The loop uses equal
increments, not a changing time step. Inspect `step.dt`, `step.steps` and
`step.stability`. After touchdown and at high load, compare
`step.recheck_stability().selected` against `step.dt`. This reads the
accepted tangent, freezes the rotation map and surface normals, and budgets
all potential tool springs. It does not advance time or change mass. It
cannot certify later contact switches or quasi-static equilibrium.

If the estimate falls below the current increment, repeat a short interval
from an earlier accepted state. Restore **the original model and clock**,
call `step.halve_time_step()` between solves, then read `step.steps` again.
This halves the remaining time step without changing the end time, material,
mass, velocity or past increments. Compare at equal physical times, including
the layer plastic increments: similar tool forces can hide a local instability.
The checkpoint retains the breakpoints (`step.summary()["halved_after"]`).
Do not halve again when restoring an already refined checkpoint.

Physical mass is the default. For a budgeted uniform factor use
`time.FixedMassScaling`. For a local estimate, pass
`mass_scaling=time.InitialMassScaling.from_tangent(target_increment=h,
maximum_added_mass_ratio=budget)`. The solver uses the assembled, free
initial tangent and the contact penalties. It computes one factor per
node for all three translations and rotations. The total added mass divided
by physical mass must stay within budget. No factor changes during the
run. Inspect `step.summary()["inertia"]` for the added mass, largest factor
and number of affected nodes. Controller indices are local, not input labels.
Compare at fixed dt with and without scaling, then refine time at fixed mass.

Use `step.solve(workers=4)` to share a worker pool across Hill48 section
blocks and independent triangulated tools with built-in contact laws.
The default is one worker. Assembly, tool motion and acceptance stay on
the calling thread. A cached search window reuses **candidate facets**,
not gaps, projections or forces. An unsupported section takes the checked
3D route, including all its layers. Read `step.summary()["last_step_sections"]`
for the fused and standard counts at the last increment of this solve.

For unobserved intermediate increments, the native explicit path can omit
the section stiffness. It still solves the local material equations. Each
accepted callback, solve endpoint and recoverable stop exposes the current
tangent for stability review or restart. To record only selected times,
call `solve(until=...)` at those stations. Do not change the step size to
reduce output frequency.
Never use worker count to change physics.

For triangulated tools, `step.contact_search_diagnostics()` reports query
and sample counts, scalar fallbacks, peak candidate pairs per batch,
motion-window reuse and elapsed seconds per tool. These counters include
preflight and rejected attempts. They start afresh on a new step, not in
the mechanical history. Read active points from the accepted tool frames.

**Dynamic press check.** At equal physical times, refining the public
example from 400 to 800 steps changed the final displacement by 0.0372%
and the upper and lower force histories by 0.0491% and 0.0499% (relative
L²). Restart at step 200 reproduced the remaining force samples and state.
Doubling the mesh resolution from 4 to 8 changed peak equivalent plastic
strain from 0.0727 to 0.0914. This local peak is **not** mesh converged.

## Four-node plastic strip

The Track B candidate uses a flat XY mesh, Q1 translations and rotation
vectors, 2 × 2 integration and the existing plane-stress layer transaction.
At each edge midpoint evaluate the rotation vector **before** constructing
the director. Dot the rotated director with the current covariant tangent,
interpolate each tied shear across the cell and map it back to the surface.
Use `operators.plastic_shell(model, thickness=..., layers=5)` for both
mesh types. The triangular formulation is unchanged. This is not S4R.
For a complete loading and unloading example run
`python examples/plastic_shell_strip.py --quad --output quad`.
Use an empty directory. Add `--stop-at-peak` and then run with
`--quad --resume quad/peak.json --output unloaded` to test a restart.

In `tests/test_plastic_shell_assembly.py`, the same unit strip test loads
and unloads both formulations. For eight quads, E = 1000, ν = 0, yield
stress 15, hardening modulus 200, t = 0.1, five Gauss layers and
M = 1.25 × 15 t²/6, the tip rotates to 0.406172224 rad and returns to
0.030947934 rad. The recovery differs by 0.060% from M L/(E I) = 0.375
rad (limit 2%). Relative energy discrepancy 0.0982% (limit 1%);
support moment error below 1e-6 of peak. Reloading a peak checkpoint
reproduces displacement, rotation and section histories to rtol 1e-9,
atol 1e-10. The bending and restart tests passed on 1, 2 and 4 ranks.
Separate checks exercise a 1.9 rad rigid rotation on a distorted mesh
and a plastic tangent against central differences (relative limit 2e-6).

### NUMISHEET '93 · candidate comparison, 2026-12-18

In the [current project](https://github.com/haoming-luo/agentfem/blob/07d315b0637e55ee3584fbc687dde8add1d8a34e/examples/numisheet93_draw_bend/case.py)
set `cell_type, nx = "quadrilateral", 175` for 1 mm pitch. For the finer
mesh and restart commands see [installed four-node restart](#installed-four-node-restart).

**Archived example only (before the mesh selector).**
For a developer reproduction, use a fresh copy of
[`numisheet93_draw_bend`](https://github.com/haoming-luo/agentfem/blob/98520803d9995b8b489821a9676c63b962b7dae6/examples/numisheet93_draw_bend/case.py).
In that copy only, import NumPy as `np` and replace the domain assignment.
Leave the existing public operator and loading stages in place:

```python
domain = mesh.mapped_grid(
    axes=(np.linspace(0., length, nx+1), [0., width]),
    mapping=lambda xy: np.vstack((xy, 0*xy[0])), cell_type="quadrilateral")
```

Use a single rank. Seat, clamp and draw to 0.25 mm; resume in a fresh
process without a stop limit so the tools unload completely. Do not reuse
the triangular solution as an initial condition. Same 175 × 5 × 0.78 mm
half strip, 1 mm pitch, five Hill layers, friction 0.144, implicit
0.125 mm increments and unchanged release policy. No fit to angles.

| Observation | Measured |
| --- | ---: |
| Maximum holder error, 70 stations from 1 to 70 mm | 2.82e-11 N |
| Maximum net vertical tool force at these stations | 7.34e-8 N |
| Punch vertical force and accumulated work at full stroke | −147.4412 N, 9463.8241 N mm |
| Holder vertical force and accumulated work | −175 N, 16.7352 N mm |
| Final outer flange, both edges and both measurement windows | −15.688123° |
| Sidewall angle and radius, both edges | 98.203899°, 262.9369 mm |
| Released XZ distance to triangular contour, 702 matched points, RMS / max | 0.8720 / 1.6171 mm |

[Abaqus](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEEXARefMap/simaexa-c-springback.htm)
reports a 17.1° unsigned Standard angle and 9–23° experimental range.
Use the [frozen sign and reference profile](https://github.com/haoming-luo/agentfem/blob/98520803d9995b8b489821a9676c63b962b7dae6/evidence/contact/numisheet93-signed-release.md).
The candidate passes the experimental envelope in both 130–165 and
135–160 mm windows; its difference from Standard is 1.412°, versus
0.515° for the existing triangular result. This is not solver parity.
This 1 mm run predates the public dispatch and constructed the same
assembly directly. Keep the triangular project default for comparison.

The resumed series contains 132 frames including the 0.25 mm start,
70 integer stations and 61 release increments. All 175 × 5 recovered
equivalent plastic strains are finite and nondecreasing. Read frames
0/35/70/131 with the installed viewer reader; warp by U and check each
layer against HDF5. Final warped positions match the profile at all 352
nodes within 6e-14 mm. The other samples are linear edge interpolations.
Released CSV SHA-256: `5d3b977eaa30814e54a936d948f0b3a4591cb96781a5f8348b9d0158a0682b26`.

Source run on macOS arm64, Python 3.11, one BLAS/OpenMP thread:
117.12 s for setup through 0.25 mm and 223.46 s from restart through
release, including form compilation and frame writes but excluding Python
startup and final project publication. No speed comparison. Separate
wheel checks from `05a7326e` outside the checkout passed 51 solid/contact
and five plastic shell tests. Wheel SHA-256:
`c352cb2d8efa0b07119a7ec698185d96fa3225cc0b6f49b2339a7768232fb9de`.

### Longitudinal refinement and tool reactions

For the two finer meshes set `nx` to 280 or 350, leave one cell across
the width and keep the same 351 export stations per edge. Run without
a stop. This samples the same two material edges every 0.5 mm. Compare
the loaded response **at the same punch travel**, not by frame index;
the adaptive release uses a different number of accepted steps.

| Pitch (mm) | Signed flange (°) | Wall radius (mm) | Punch Fz (N) | Punch work (N mm) | Holder work (N mm) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | −15.688123 | 262.94 | −147.4412 | 9463.8241 | 16.7352 |
| 0.625 | −16.404474 | 250.60 | −147.3230 | 9457.2073 | 16.8282 |
| 0.5 | −16.551534 | 248.38 | −147.2595 | 9454.9750 | 16.8380 |

The two finer runs use the public factory. At each of the 70 integer
stations, check the holder force against −175 N and the sum of vertical
tool forces against zero. Maximum absolute errors were 2.94e−11 N
and 7.57e−8 N respectively (limits 1e−5 N). At 70 mm the punch moment
about global Y changed from −4271.39 to −4278.31 N mm. Maximum change in
the punch force curve was 0.0815% of the finer peak.

Between the last two meshes the four angle readings changed by 0.1471°
(limit 0.5°), the 702 XZ distances had RMS 0.1425 mm (limit 0.5 mm)
and maximum 0.2644 mm, and final punch work changed by 0.0236%
(limit 2%). The first refinement alone changed the angle by 0.7164°
and RMS by 0.6846 mm. These are project screens for global response,
not a tolerance on the experiment or a local pressure convergence test.
The final angle magnitude differs from Standard by 0.5485°.

Across 140 and 141 frames respectively, every cell's five recovered
plastic strains were finite and nondecreasing. At frames 0, 35, 70 and
last, all five arrays read by the viewer matched HDF5. The final warped
edges, interpolated at the export stations, agreed within 4e−14 mm.
SHA-256 for each released profile (280 then 350 cells):

- `686bc3b53bee86b9ba2f7c97244d2ca711cc04a43e4b370273f7f4444353839e`
- `b3b5d7b99c9cb0cd1bab963768d7cd98009f047e8873be0a387e123d58d84d14`

### Installed four-node restart

In a fresh project use `cell_type, nx = "quadrilateral", 350`.
Keep the steel table, 0.125 mm travel increment, holder, friction, layer
count and unloading rule unchanged. Run each command in a new process:

```sh
agentfem check
agentfem run --name draw -- --until 35
agentfem verify outputs/001-draw/result.json
agentfem run --name release -- --resume outputs/001-draw/forming/states/stroke-35
agentfem verify outputs/002-release/result.json
```

Both manifests verified. The 36- and 106-frame series share the 35 mm
state. Match by accepted coordinate, not by concatenating indices. Against
the continuous 350-cell run above, all 141 distinct frames had identical
reference geometry, topology, U, UMAG, UR_CELL and SP1–SP5. All five
recovered strain histories were nondecreasing. The 70 integer-mm tool
stations matched the continuous force and work table exactly. Maximum
holder and vertical balance errors were 2.87e−11 and 7.52e−8 N. At 70 mm
the punch moment about global Y was −4278.3142 N mm. The release CSV
matched the continuous file hash. After warping the final viewer grid by
U, edge XZ coordinates agreed with that CSV within 5.7e−14 mm. Group by
width edge before sorting by initial X: roundoff in Y can reorder a tip.

The four signed readings were −16.551534°. Compared with the
[original triangular run](https://github.com/haoming-luo/agentfem/blob/07d315b0637e55ee3584fbc687dde8add1d8a34e/evidence/contact/numisheet93-054-parity.json),
the flange angle differed by 0.03381° and punch work by 0.0181%.
Against the [triangular contour](https://github.com/haoming-luo/agentfem/blob/07d315b0637e55ee3584fbc687dde8add1d8a34e/evidence/contact/numisheet93-reference-pitch-released.csv)
at 702 matched material points, RMS / maximum XZ distance was
0.04558 / 0.07486 mm. The triangular mesh has a different interpolation
and pitch; these are cross-discretization differences, not restart errors.
No explicit mass scaling was used in this implicit test.

2026-12-19, runtime b5260f76, macOS arm64, Python 3.11, serial, one BLAS/OpenMP thread.
Runs `20261219T055445Z-5f58ee` and `20261219T055644Z-94e11b`.
SHA-256: wheel `be740b3ef11ce7efce0ff6af20d5fe0e12d70fdf3a756f7f622e548fc1ba03cd`,
edited case `cce16240ff0a04f342bb82d1370266e02fa4eea8520ecd1147178477669527b2`,
steel `31ae10af9cd0f0709923487746bfa6b4f9a03b9b4440a23de7f375c116e175d2`.

### Explicit loading to implicit release: transfer test only

[`test_quad_shell_handoff.py`](https://github.com/haoming-luo/agentfem/blob/98520803d9995b8b489821a9676c63b962b7dae6/tests/test_quad_shell_handoff.py)
uses a two-cell strip constrained to axial motion. A quintic end displacement
drives a free centre section with lumped mass and central differences.
At peak travel, check centre kinetic energy / external work below 1e−4
and the centre residual norm / end force below 1e−3. In this test the
fast ramp fails both (0.109 and 0.901). Slower ramps of 30 and 60 time
units pass. Restore the accepted DOFs and full five-layer snapshot
exactly in a fresh assembly, remove the end load, and solve statically.

Residual extensions were 0.01075377 and 0.01074539, compared with
0.01074661 for 120 static increments. Require decreasing relative error
below 1% and layer plastic strain within 1% of the static result.
Ten static increments reversed the error trend; an independent 240-step
control (0.01074520) confirms it after refinement. This tests state
transfer, not explicit shell contact, rotational inertia or a general
dynamic restart. NUMISHEET above remains fully implicit.

### Contact bending: explicit press to implicit release

Run `python -m pytest -q tests/test_quad_shell_contact_handoff.py`.
This serial experiment reuses central differences, the existing five-layer
transaction and the normal shell checkpoint. It does not add a Step or
change the implicit default. It tests fixed-axis rotation, not arbitrary
3D rotational inertia, friction history or transient restart.

The unit square uses two Q1 elements, t = 0.4, density 1000, Hill48 with
unit ratios, E = 1000, ν = 0 and flow stress 15 + 200 p. Clamp the left
edge, allow X/Z translation and Y tilt. A frictionless line tool presses
the **top face** of the right edge down 0.15 with stiffness 80 per unit
length. Translation weights integrate ρ t N; rotary weights use t²/12
times these masses. Initial open/closed linearized critical increments
from the free generalized eigenproblem are 0.35162/0.35123. These are
not nonlinear time-step guarantees.

The private initial tangent probe assembles the current contact branch
and rolls back the layer trial. For symmetric positive semidefinite free
stiffness K and diagonal translational and rotational mass M, set
B = M^(−1/2) K M^(−1/2). The fourth power of the spectral radius is at
most the largest row sum of |B|⁴ (entrywise absolute value before the
power). Four sparse products with a vector of ones obtain that bound
without forming a dense matrix. With safety 0.8 the open/closed estimates
are 0.27287/0.27256, versus 0.24886 for one absolute row sum. Increasing
the line penalty to 8000 puts the closed estimate below 0.2; the open
estimate stays above it. This checks the fixed tangent only, not positive
definiteness, rate dependence, or later contact changes. See also the
[Abaqus discussion of changing frequencies](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEANLRefMap/simaanl-c-expdynamic.htm).

Quintic travel over T, then hold for 80 time units. Mass-proportional
damping coefficient 0.08, loss estimated by midpoint quadrature. No mass
scaling. Before transfer require kinetic energy / tool work < 1e−4,
free force norm / peak force and free moment norm / (peak force × length)
each < 1e−3. A T=3 ramp without a hold fails before checkpointing.
Restore displacement, rotation and every layer array exactly in a fresh
assembly, then remove the tool and equilibrate with no inertia or damping.

The independent all-static path uses **the same element and material**
with 160 travel increments. Reference peak force 1.07309539, tool work
0.10501300, released tip −0.06061132, peak plastic strain 0.03474779.
Compare 160 common travel positions. Normalize force and all five layers'
plastic strain errors by the respective reference peaks. Each layer must
agree on yielding and first yield within one station.

| T / Δt | Force | Layer strain | Released strain | Work | Damping loss / work | Released tip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Limit | 2% | 2% | 2% | 2% | 1% | 1% |
| 320 / 0.2 | 1.017% | 0.249% | 0.014% | 0.788% | 0.773% | 0.011% |
| 640 / 0.2 | 0.529% | 0.142% | 0.016% | 0.399% | 0.388% | 0.013% |
| 320 / 0.1 | 1.017% | 0.250% | 0.015% | 0.789% | 0.773% | 0.012% |

The loading-rate study follows the reasoning in the
[Abaqus springback example](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEEXARefMap/simaexa-c-springback.htm).
This small case isolates transfer, not agreement with that forming experiment.

## Public shell workflow

For a flat plastic shell created with `operators.plastic_shell`, a load
stage can publish its last accepted result through the ordinary Step:

```python
bend = model.step(kind="nonlinear_static", target=shell, amplitude=loading,
                  incrementation=increments, duration=duration, output="bent.xdmf")
result = bend.solve_result(section_fields={"equivalent_plastic_strain": (1, 3)},
                           strict_output=True)
```

This writes the accepted displacement, cell-centre rotation and requested
Gauss layers. Use the stage's actual layer numbers. A curved chart requires
its physical reference geometry and is not exported by this route. A plain
`solve()` still returns the underlying solved field. For a history across
several named stages use one accepted-frame writer, as in the draw-bend project.

On the smooth initial-chart test route, distributed dead loads are defined
per physical reference area or edge length. The map
`X(s,t)=(2s+t,3 sin(t),3(1-cos(t)))` on a unit square has area 6 and
edge lengths 2 and √10. Three independent unit virtual motions recover
area-force work 12, edge-force work 5√10 and edge-couple work 14. A chart
edge length of one would give the wrong force. This check does not qualify
a follower pressure or curved-face tool contact.

The original development gate reused existing material updates, UFL assembly, PETSc solvers,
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

## Finite-strain material bridge

The private `constitutive._surface_material` candidate reuses the existing
finite-strain J2 provider and its full `dP/dF` tangent. In a local reference
frame, it prescribes the first two columns of F, solves the third column for
`P[:,2]=0`, and condenses the tangent. A rigid spatial rotation transforms P
and the condensed tangent consistently. This is a traction-free
membrane/thickness reduction; transverse shear is not supplied by this solve.

Thickness integration returns reference force and moment tensors (each 3×2)
and a 12×12 tangent conjugate to the midsurface tangent gradient and director
gradient. It is deliberately distinct from the small-strain engineering 6×6
section above. Prescribed tangent gradients must be affine through reference
thickness. Offset changes the moment origin and the tangent consistently.

An independent equibiaxial Hencky/perfect-J2 discriminator uses
`lambda=1+k*z`, `tau=clip(E/(1-nu)*log(lambda), -Y, Y)` and `P=tau/lambda`.
Adaptive scalar integration split at the elastic/plastic transitions provides
the reference N and M. Gauss 5/11/31 convergence reaches <0.5% moment error.
The small nonzero nominal membrane force is retained, not forced to the
small-strain symmetric-section answer. Fixed-history directional tangent
error must remain <2e-6; the step-size sweep is retained in the evidence.

The first 12×12 tangent check failed this gate with a local solve tolerance
of 1e-11. Tightening the local constraint solve to 1e-13 reduced the error to
about 5e-7 across three difference steps; the acceptance gate was unchanged.
Stress-unit scaling, failed-trial immutability, moment-origin transformation,
rotated tangent covariance and array-encoded history replay also pass.
Array replay is a local constitutive check, not global plastic-shell restart.
An additional finite-strain section unloading check solves zero membrane force
and zero moment from fixed accepted layer histories. The example reaches
mid-surface stretch 0.9999986483 and residual curvature 0.0276734965 (loaded
curvature 0.04), with unchanged plastic states and residuals below 1e-8.

The private `SurfaceSectionQuadrature` now connects these layers to the
existing quadrature transaction and portable checkpoint implementation. Layer
histories, corrected deformation gradients and section coefficients are
committed or rolled back together. Local evaluation completes on every rank
before any trial field is published; a material failure on one rank triggers
collective rollback. Thickness, offset and integration rule participate in
checkpoint identity. Serial/2/4-rank failure and replay checks pass, including
empty partitions. A spatially varying section written on four ranks also
restores and continues on one/two ranks. This verifies the material-state
infrastructure independently of the global strip test below.

## Global plastic loading, springback and joint restart

The private flat-XY candidate couples actual finite-strain J2 layer updates
to the P2/CR shell. Each SNES residual and Jacobian probe starts from the
accepted layer history. Transverse shear and drilling use the elastic terms
of the finite-rotation foundation; this is not a through-thickness shear
plasticity model. The shell uses a total rotation vector, not a rotation
chart supporting arbitrary accumulated revolutions.

The unit-length, unit-width cylindrical strip has thickness 0.1, E=1000,
Poisson ratio zero, yield stress 15 and isotropic hardening modulus 200
(consistent units). A left clamp, zero lateral displacement and restrained
off-axis rotations select cylindrical bending. The right edge is free in
translation and bending rotation: its dead end moment reaches 1.25 times
the first-yield moment, then returns to zero. With five thickness points,
the recovered tip angle is compared to the independent elastic-unloading
prediction M L/(EI) = 0.375 rad. This checks the **change** in angle to 2%;
it is not an independent exact solution for the residual angle.

The peak checkpoint records the mixed displacement/rotation field and all
layer states under one generation; the scientific manifest is published
last. A new solution and section read this checkpoint and solve the unloading
branch. All final mixed DOFs and all section history/coefficient arrays
must match the continuous run (rtol 1e-9, atol 1e-10). Tested at one, two
and four ranks. A full-step Newton trial on the initial four-subdivision mesh
was rejected by the transverse material stability guard; the verified
three- and four-subdivision cases use backtracking and ten load increments.
Recovered rotations were 0.37455725 and 0.37488915 rad respectively.
The finer mesh also passed restart. This is a two-grid check, not a
convergence order estimate. The thickness rule was fixed for both meshes.

## Global acceptance still required

The private `section_internal_forms` bridge assembles
`R = integral(r · delta(g))` and
`K = integral(delta(g) · A · Delta(g) + r · Delta(delta(g)))`.
The second term is the geometric tangent from nonlinear director kinematics;
it must not be omitted when using the condensed material tangent. A synthetic
quadratic section potential on a distorted P2/CR surface independently checks
both assembled forms against full automatic differentiation (relative matrix
error <1e-12). This validates the chain rule, not a coupled plastic-shell solve.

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
- [Sandia modular plane-stress plasticity](https://www.sandia.gov/files/sierra/SM_LAME_5_30/main/models/modular_plane_stress_plasticity.html):
  a reusable constrained material update with separate hardening choices.
  Its objective-rate formulation is not identified with this finite-strain
  logarithmic J2 implementation; each uses its own stress/tangent convention.
- [COMET rotation parametrization](https://bleyerj.github.io/comet-fenicsx/tours/beams/finite_rotation_nonlinear_beam/rotation_parametrization_description.html):
  rotation-vector exponential map and zero-angle behavior. Beam examples do
  not validate shell plasticity; the tests above are independent discriminators.
- [Abaqus shell section integration](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEKEYRefMap/simakey-r-shellsection.htm):
  integration choices and section points. This implementation explicitly uses
  Gauss integration; it does not silently inherit a Simpson default.

No external shell package is required. Scientific tests and their tolerances
are separate from CI status. P92 fitting remains paused.

## Loaded strip: checks that distinguish equilibrium from accuracy

On the three-subdivision mesh, four MPI ranks, identical load path and
material, the measured residual end rotations for 5, 7 and 11 Gauss points
were 0.03052115, 0.01921298 and 0.02254103 rad. The 7-to-11 change fails
the 2% residual-rotation gate. Do not select five layers merely because the
elastic recovery angle agrees with beam theory. Reproduce and extend with
`mpiexec -n 4 python tools/verify_shell_thickness.py`.

At 19 and 31 points the residual rotations were 0.02368721 and 0.02364886 rad:
the final change of 0.162% passes the same 2% gate on this mesh. Energy
imbalance was below 0.118% across the entire sweep. See
`evidence/contact/2026-12-03-shell-thickness-release.json` for the raw values
and the retained MPI resource failure. No universal layer count is implied.

Over all accepted increments, those three runs had maximum support-moment
imbalance below 2.1e-11 of peak applied moment. Trapezoidal external work
versus elastic storage, hardening, plastic dissipation and shear/drilling
energy differed by at most 0.092% of half the peak moment times peak rotation
(gate 1%). These are bending-strip checks, not forming-process validation.

## Independent curved release and future experimental comparison

`test_curved_shell_release.py` integrates the rotation of a circular strip's
unit tangent along its arc, independently of the finite element mesh. For a
small uniform change in curvature k and arc parameter b, the displacement is
k R² (0, sin(b) − b cos(b), b sin(b) + cos(b) − 1). A clamp fixes the origin
and orientation; no registration or fitted scale is used. The maximum
Cartesian displacement error over all displacement nodes is 0.0831% of the
analytic tip displacement on four ranks (gate 2%). This isolates the elastic
shape change under a released moment, not an initially curved J2 loading history.

For a separate physical reference, [Gnaeupel-Herold et al., MSEA 399
(2005), Table 1](https://www.nist.gov/system/files/documents/lightweighting/MSE-A-399-2005-26-32.pdf)
report measured top/middle/bottom AISI-1010 split-ring openings of
12.9(2), 10.4(2), 7.4(2) mm. Hold out these openings. Use intact-ring stress
profiles and the corresponding wall geometry for initialization, not the
split-ring stresses. The authors' 11.8(4) mm prediction is not AgentFEM data.
Openings constrain one dimension of shape, not the entire residual contour.

The private face-position primitive uses the signed distance along the rotated
director. Its virtual work recovers the analytic reaction torque on either
face. It does not implement contact search, switching or thickness evolution.
General plastic curved shells still need oriented reference frames and a
consistent reference metric through the thickness; removing the XY geometry
check is not a valid extension.

For that extension, write the reference and trial layer positions as
`X(z) = X0 + z D` and `x(z) = x0 + z d`. The reference tangents are
`X0,α + z D,α`; both the layer deformation gradient and its integration
weight must use these tangents. Even if the position is affine in z, the
deformation gradient relative to this varying basis generally is not.
The current affine-column section contract therefore cannot simply accept a
curved mesh unchanged. Keep the material update, quadrature transaction,
solver and result contract; isolate the geometric pullback and its variation.
First require zero stress at rest, rigid-motion invariance, recovery of the
flat limit and the released curved profile above. Separately qualify a plastic
residual contour and the physical face contact work before enabling forming.

### Smooth initial chart and split-ring comparison

The private plastic assembly now accepts a fixed smooth three-component
placement over an oriented XY parameter mesh. Each layer pulls back its
tangent columns with its own reference Jacobian; its determinant weights
the virtual work and its inverse also transforms the material tangent.
An unequal-scale, skew, doubly curved patch checks rest, translation and a
finite oblique rigid rotation (layer metric error <1e-12, generalized stress
<1e-10 in test units). A separate plastically strained state checks the
assembled directional derivative to 2e-5 relative. Folded thickness is
rejected. This is one regular chart, not automatic CAD/atlas generation.
Restart checks the fixed chart expression as well as the parameter mesh,
material, section and load path. A 2-rank plastic checkpoint was continued
on 4 ranks and on 1 rank; translating the chart invalidates it. This restores
the same sheet. It does not transfer histories onto a newly cut mesh.

For verification loads at either shell face, the physical position now uses
that same chart, and the Newton matrix includes the derivative of the
external virtual work. Tests compare both signs of the offset against an
inclined sheet's exact torque and solve a free sheet on a normal spring.
The [NUMISHEET BM3 specification](https://doi.org/10.1088/1742-6596/734/2/022003)
supplies a separate experimental target; input and test records are in
`evidence/contact/2026-12-03-bm3-foundation.md`.

The [NIST paper](https://www.nist.gov/system/files/documents/lightweighting/MSE-A-399-2005-26-32.pdf)
provides intact-ring stress profiles as well as independent openings. Using
only the intact middle-ring average as load input, an elastic release with
the existing curved-shell operator gives 8.471 mm on the finest mesh versus
10.4(2) mm measured. This is a failed physical check despite mesh convergence.
The analytic ring reduction gives 8.691 mm. Neither is a complete
plastic forming simulation. Verify before-cut geometry, hoop stress
integration near both skins, axial stress/width effects and the definition
of the measured cut opening before attributing the discrepancy to a material
law. Do not calibrate these quantities to the held-out openings.
Inputs, mesh results and assumptions are in
`evidence/contact/2026-12-03-nist-split-ring.json`. No new forming/contact
combination is admitted by these tests.
