# AgentFEM 0.5.5 development | spatial shell contact

**Local P0 verification passed within the scope below.** Branch
`feat/055-spatial-shell-contact`, Track B base `868eda05`, implementation
`9c073a0e`, validation and example `40567b7c`. The
[measurements](spatial-shell-055.json) include the specific wheel digest,
input digest, pilot results, tool records at selected frames, field file
hashes and restart comparisons. [Reproduction commands](../../validation/spatial_shell/README.md)
and [the public example](../../examples/spatial_shell_press/case.py) are versioned together.

The numerical path is implicit and quasi-static. A flat XY sheet has finite
rotations, through-thickness history and fixed contact thickness. Translation
is prescribed independently on each rigid surface. All spatial solves here
used one MPI rank on macOS arm64, Python 3.11, DOLFINx 0.11. A developer wheel
was installed to a fresh target on the existing numerical runtime, with
out-of-tree projects. No customer geometry was used.

## L1 | geometry, equilibrium, friction and failure

20 focused tests passed on source and installed package. Triangle and
four-node shells reproduced the two-sided patch with a 0.2 mm thickness,
−0.01 mm translation and opposite forces of 20 N. A change of thickness
Δt shifted the sampled initial gap by Δt/2. A sphere offset by 8 mm
gave 39.8943 N and 319.1544 N mm against the closed-form penalty integral.
For the triangle cap, the BVH distance was checked against every facet
and the gap error decreased at each refinement. The seam test used
independent unconstrained residual assembly at fixed supports to recover
force and torque, including the shear lever arm. Contact tangent checks
covered smooth sticking and sliding branches with three perturbation sizes.

Other gates include the nominal 1 m frictional wedge solution, μ = 0,
orthogonal and oblique slip, reversal, loss and recovery of contact,
rejected trial, damaged checkpoint and an interrupted field series.
An ambiguous nearest point on the working surface fails. In an early
refinement, a far-away sample had tied closest points on an open rim.
Only when all tied candidates lie on a rim explicitly declared
`leave` can the solver exclude them together.

## L2 | existing profile route

The unchanged NUMISHEET ’93 project completed 560 forming increments,
70 stations and 141 field frames including the release. Both edge angles
have magnitude **16.585345°**, unchanged to six decimal places. The
[reported Abaqus/Standard value](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEEXARefMap/simaexa-c-springback.htm)
is 17.1°, a difference of 0.515°. This protects the established profile,
holder and exponential law. A separate clamped strip with a common
linear penalty passed the 2% gates on peak force, work and released shape
for a planar profile and its swept triangular surface.

## L3 | public hemispherical stretch

The [published reference](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEEXARefMap/simaexa-c-thinsheetstretching.htm)
and [material table](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/thinsheetstretching_sax1.inp)
define a 50.8 mm radius punch, 6.35 mm die radius, 0.85 mm sheet and
friction coefficient 0.275. AgentFEM used 9 layers. Four radial and
four hoop nominal strain readings per stroke were approximated from
the published Standard plots. Gauge radius is measured before forming.
These are engineering comparisons to plotted numerical data. There
was no new Abaqus run or independent experimental strain acquisition.

| Stroke (mm) | 16 × 16 RMSE (pp) | 24 × 24 RMSE (pp) | 24 × 24 max error (pp) | Interval max penetration (mm), 24 × 24 |
|---:|---:|---:|---:|---:|
| 18.6 | 0.209 | 0.115 | 0.212 | 0.006716 |
| 28.5 | 0.485 | 0.357 | 0.735 | 0.007866 |
| 34.5 | 0.857 | 0.668 | 1.382 | 0.007340 |

The 12 × 12 pilot at 10000 N/mm³ exceeded the 0.0085 mm penetration
limit, reaching 0.07145 mm. With 200000 N/mm³ both subsequent meshes
passed the 1.5 pp RMSE and 3 pp maximum point gates and stayed below
1% of thickness. The pilot changed both mesh and stiffness, so it
does not isolate their individual effects.

## L4 | off-axis full sheet, withdrawal and restart

The 120 × 80 × 1 mm blank is clamped at its x ends only. A triangulated
ellipsoidal cap presses 4 mm at y = 8 mm. Two independent cylindrical
supports carry the bottom. The demonstration mesh gave 2330.705 N peak
punch force, a contact centroid at y = 7.957 mm and 43 accepted loading
increments with each of the three loads exceeding 1% of peak punch force.
The mirrored and 90° in-plane rotated runs agreed after mapping back
within 1.2 × 10⁻¹² across the compared norms, including axial-vector
transformation of moments. The threshold was 0.1%. Three section paths
contain 183 material points. Both prescribed withdrawal and relaxation of
frozen peak loads ran. Only prescribed withdrawal is used below.

| Independent change | Peak force | Punch work | Unloaded displacement profiles |
|---|---:|---:|---:|
| Punch facets 3200 → 12800 | 0.006% | 0.034% | 0.025% |
| Max increment 0.025 → 0.0125 | 0.046% | 0.060% | 0.057% |
| Normal penalty 100000 → 200000 N/mm³ | 0.287% | 0.052% | 0.167% |
| Sheet 140 → 560 quads | 5.522% | 7.452% | 8.976% |
| Sheet 560 → 1260 quads | 0.554% | 1.308% | 1.491% |

The first mesh change failed the 3% threshold. The last pair passed it.
Use the finest **2189.81 N** and **3743.87 N mm** for this refinement
study. The quick example intentionally uses 140 quads. The largest
loading penetration across the listed runs was 0.00801 mm or less.
This is a self-convergence and transformation check. The asymmetric tool
has no independent second-solver reference here.

### Installed output

ParaView 6.1.1 pvpython traversed 90 XDMF frames, applying Warp By Vector
once. The minimum z at increments 0, 47, 56 and 89 was respectively
0, −4.023543, −3.364967 and −3.364967 mm. All tools were unloaded by
increment 56. The VTP reader found 3780 samples. An independent XML/HDF5
reader checked the fixed geometry, five plastic fields, pressure and shear
resultants, moments, per-tool poses and time sequence. Reloading the
peak in a separate process reproduced all 42 following frames without
a repeated peak. Maximum differences were zero in U, rotation, the five
recovered layer strains, force, moment, work and frictional dissipation
under this build. The automated reader check did not include manual
desktop playback.

### Integration boundaries

The final scoped suite passed 339 serial tests. The two rank-dependent
tests skipped in serial passed separately on two ranks. The 20 documentation
tests passed independently. The focused installed tests are a repeated
check, not an additional 20 distinct cases. Repository-wide CI, other
architectures and customer application approval remain outside this record.
The original force-controlled square box, combined multi-axis tool control,
tool rotation, deformable self-contact and distributed spatial friction
are outside the 0.5.5 scope.

## L5 pilot | inverse tool motion

One spatial tool can follow a prescribed total projected force on a
monotone path at fixed increments. Tests on both shell interpolations
recover 0.01 and 0.02 mm travel at 10 and 20 N, including checkpoint
recovery. A target outside the bracket rejects the increment and
preserves accepted contact samples, work and layer history.

The installed [off-axis test](../../validation/spatial_shell/force_control.py)
used the L4 geometry with a shorter stroke and a softer contact penalty.
At the original penalty of 100000 N/mm³ the first fixed 0.1 mm increment
failed Newton convergence. The pilot therefore compares both controls
at 2000 N/mm³, without changing the L4 example or its acceptance gates.
The four direct loads span 6.92 to 131.73 N. See
[installed measurements](spatial-shell-force-pilot.json) for all stations.
This checks inverse equilibrium and history consistency over a short
branch. Large-travel holder control with adaptive increments and the
full square-box reference remain open.
