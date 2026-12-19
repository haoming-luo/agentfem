# AgentFEM 0.5.5 development | spatial shell contact

**Local P0 verification passed within the scope below.** Branch
`feat/055-spatial-shell-contact`, Track B base `868eda05`, contact revision
`d2113aae`. The
[measurements](spatial-shell-055.json) include the specific wheel digest,
input digest, pilot results, tool records at selected frames, field file
hashes and restart comparisons. [Reproduction commands](../../validation/spatial_shell/README.md)
and [the public example](../../examples/spatial_shell_press/case.py) are versioned together.

The numerical path is implicit and quasi-static. A flat XY sheet has finite
rotations, through-thickness history and fixed contact thickness. The spatial L3 and L4 runs use prescribed
translations. L5 checks inverse loading. All spatial solves here
used one MPI rank on macOS arm64, Python 3.11, DOLFINx 0.11. A developer wheel
was installed to a fresh target on the existing numerical runtime, with
out-of-tree projects. No customer geometry was used.

The JSON records separate wheel digests. L2 uses the unchanged profile
route on the earlier pilot build. L3 and the ParaView check use the
first-touch correction. L4 playback on the final build has identical
tool history to that check. The final inverse test uses local bracketing.
The records at `7eda6629` retain the earlier reference runs.

## L1 | geometry, equilibrium, friction and failure

30 spatial tests passed on the installed package. Triangle and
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

**First-touch correction.** For an increment that closes an initial gap,
the active slip is f P Δx, where P is the tangent-plane projector.
Differentiating f requires P Δx in the product rule. Four finite-difference
checks failed on the previous build and passed after correcting that term
(plane and sphere, sticking and sliding). Adaptive steps now cut back on
an ambiguous trial projection. Preflight, fixed steps and exhausted retries
still fail. No ambiguous projection is accepted.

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
| 28.5 | 0.485 | 0.355 | 0.733 | 0.007870 |
| 34.5 | 0.857 | 0.667 | 1.380 | 0.007340 |

The 12 × 12 pilot at 10000 N/mm³ exceeded the 0.0085 mm penetration
limit, reaching 0.07145 mm. With 200000 N/mm³ both subsequent meshes
passed the 1.5 pp RMSE and 3 pp maximum point gates and stayed below
1% of thickness. The pilot changed both mesh and stiffness, so it
does not isolate their individual effects.

## L4 | off-axis full sheet, withdrawal and restart

The 120 × 80 × 1 mm blank is clamped at its x ends only. A triangulated
ellipsoidal cap presses 4 mm at y = 8 mm. Two independent cylindrical
supports carry the bottom. The demonstration mesh gave 2330.704 N peak
punch force, a contact centroid at y = 7.957 mm and 39 accepted loading
increments with each of the three loads exceeding 1% of peak punch force.
The mirrored and 90° in-plane rotated runs agreed after mapping back
within 1.2 × 10⁻¹² across the compared norms, including axial-vector
transformation of moments. The threshold was 0.1%. Three section paths
contain 183 material points. Both prescribed withdrawal and relaxation of
frozen peak loads ran. Only prescribed withdrawal is used below.

| Independent change | Peak force | Punch work | Unloaded displacement profiles |
|---|---:|---:|---:|
| Punch facets 3200 → 12800 | 0.006% | 0.030% | 0.025% |
| Max increment 0.025 → 0.0125 | 0.049% | 0.057% | 0.058% |
| Normal penalty 100000 → 200000 N/mm³ | 0.302% | 0.046% | 0.167% |
| Sheet 140 → 560 quads | 5.522% | 7.456% | 8.976% |
| Sheet 560 → 1260 quads | 0.554% | 1.308% | 1.491% |

The first mesh change failed the 3% threshold. The last pair passed it.
Use the finest **2189.81 N** and **3743.87 N mm** for this refinement
study. The quick example intentionally uses 140 quads. The largest
loading penetration across the listed runs was 0.00801 mm or less.
This is a self-convergence and transformation check. The asymmetric tool
has no independent second-solver reference here.

### Installed output

ParaView 6.1.1 pvpython traversed 84 XDMF frames, applying Warp By Vector
once. The minimum z at increments 0, 41, 50 and 83 was respectively
0, −4.023544, −3.364972 and −3.364972 mm. All tools were unloaded by
increment 50. The VTP reader found 3780 samples. An independent XML/HDF5
reader checked the fixed geometry, five plastic fields, pressure and shear
resultants, moments, per-tool poses and time sequence. Reloading the
peak in a separate process reproduced all 42 following frames without
a repeated peak. Maximum differences were zero in U, rotation, the five
recovered layer strains, force, moment, work and frictional dissipation
under this build. The automated reader check did not include manual
desktop playback.

### Integration boundaries

The final scoped suite passed 350 serial tests. The two rank-dependent
tests skipped in serial passed separately on two ranks. The 20 documentation
tests passed independently. The focused installed tests are a repeated
check, not an additional 31 distinct cases. Repository-wide CI, other
architectures and customer application approval remain outside this record.
Independent simultaneous force axes,
tool rotation, deformable self-contact and distributed spatial friction
are outside this test scope.

## L5 pilot | inverse tool motion

One spatial tool can follow a prescribed total projected force on a
monotone path at fixed increments. Tests on both shell interpolations
recover 0.01 and 0.02 mm travel at 10 and 20 N, including checkpoint
recovery. A target outside the bracket rejects the increment and
preserves accepted contact samples, work and layer history.

The installed [off-axis test](../../validation/spatial_shell/force_control.py)
uses the L4 penalty of 100000 N/mm³, friction coefficient of 0.12
and the same three tools. An early build failed to converge at 0.1 mm
and a lower-penalty trial established inverse consistency. After the
first-touch tangent correction, a distant equilibrium trial could still
jump across contact changes. The solver now brackets the target locally.
Each trial reuses only the iterate and starts with committed histories.

The four direct loads span 7.09 to 143.52 N over 0.1 to 0.4 mm.
The recovered travel differed by at most 1.49e-12 mm, punch force by
1.61e-10 N, support forces by 3.16e-8 N and punch work by 4.79e-11 N mm.
See [installed measurements](spatial-shell-force-pilot.json). This is
a short-branch inverse consistency check. See the [square cup follow-up](square-cup-055.md) for adaptive holder control,
40 mm draw-in measurements and remaining experimental discrepancies.


## Release preview | figures from accepted frames

All three figures use physical deformation scale. The comparison plots
are identified separately from the three-dimensional capability example.

![Hemispherical stretching, equivalent plastic strain and force versus stroke](../../docs/assets/images/release055/AgentFEM-01-Hemispherical-stretching.png)

L3. Reflected quarter mesh, viewed from below. The force is four times
the compressive axial force on the quarter sheet. Color shows the maximum
equivalent plastic strain across nine section points, distinct from the
nominal radial and hoop strain gauges in the comparison table.

![Formed and released NUMISHEET profiles](../../docs/assets/images/release055/AgentFEM-02-NUMISHEET93-springback.png)

L2. The mirrored steel strip is a profile-contact regression. The white
segment marks the 130–165 mm material window used for the flange fit.
The angle shown is the magnitude of the measured signed angle.

![Eccentric punch at full stroke with the two cylindrical supports](../../docs/assets/images/release055/AgentFEM-03-Off-axis-stamping.png)

L4. The 140-cell preview shows tool positions at peak stroke, with
finite display lengths for the analytical cylinders. Use the separate
mesh study above for convergence. This is a synthetic benchmark geometry.
