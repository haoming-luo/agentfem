# Native Windows feasibility · what has actually been tested

**2026-12-20 · research for the [portable project plan](../portable_projects.md)**.
Native Windows **passed installed tests for elasticity, heat, nonlinear
diffusion, J2, creep, viscoelasticity and creep heat feedback**. This is a
development branch, not a release. The current supported Windows installation
route remains [WSL2](../windows_agent_installation.md).

## Native direct solves · B branch 410f35e7

**An explicit solver is part of the model's execution contract.** The Windows
lock now requests [python-mumps 0.0.6](https://anaconda.org/conda-forge/python-mumps)
with [MUMPS 5.8.2, sequential](https://anaconda.org/conda-forge/mumps-seq).
Both come from conda-forge. No locally compiled wrapper, MPI MUMPS build or
PETSc emulation is required on the consumer. The default direct solve remains
unchanged. A named MUMPS solve must use MUMPS, including the two right-hand
sides in a coupled sheet/tool correction. Other PETSc options are not aliases.
Use one rank with real double precision. ICNTL(24) enables deficient-pivot
detection; reject nonzero INFOG(28) before solving. See the
[MUMPS user guide](https://mumps-solver.org/doc/userguide_5.8.2.pdf).

The 529-kernel pack adds 54 kernels for flat triangular and quadrilateral
shells. An XZ profile acts on the midsurface with exponential normal pressure,
scalar penalty Coulomb friction and optional end face. Radius, pose, tool axes,
motion, pressure and slip parameters are live data. The pack contains no
benchmark mesh, material table or load schedule. Curved references and other
unregistered tool laws still need the full runtime. The independent 3D
spatial-tool path is unchanged for a default-LU square cup.

### Windows installed verification · separate the two batches

[The first full run](https://github.com/haoming-luo/agentfem/actions/runs/50613010723)
used [build 3cb97092](https://github.com/haoming-luo/agentfem/actions/runs/50612390828).
All four projects ran and verified. An independent comparison then **failed**
on one of 560 section tangents after releasing the off-centre press.
The displacements differed by less than 8e-13 mm, but the maximum tangent
difference was 10,830.64. An accepted secant predictor continued to drift
after all tools had lifted off. At a point on the yield surface this
changed the active branch. Green execution checks alone missed it.

* `d8e0ace9`: after factorization, check the scaled MUMPS pivot extrema
  (RINFOG 20/21) against the same relative floor as the default LU.
  INFOG(28) alone missed a free translation on a bar with 8,192 unknowns.
  This is a singularity diagnostic, not a condition number estimate.
  The fixed-end control must recover a linear displacement. On the Mac
  serial installation, all 1,680 HDF5 datasets of the three original
  named-solver projects were identical before and after this check.
* `410f35e7`: for adaptive prescribed spatial tools with zero traction at
  **every** sample, start the next solve from the accepted equilibrium.
  Re-evaluate every load, contact, material point and convergence test.
  The free segment must remain stationary, with an unchanged final tangent.
  Recontact must still produce load. Neither the yield law nor its
  tolerance changed. A force-controlled tool uses a separate path.

The Windows builds ran on hosted x64 workers. The consumer installed
the platform wheel in a fresh prefix without activation, PETSc, JIT or
a compiler on PATH. These are not the joint A/B installer or clean
Windows 11 desktop tests. Identify the kit by commit and digest, not
its development version string. [Numerical record](windows_native_056/mumps_parity.json).

[Windows build 410f35e7](https://github.com/haoming-luo/agentfem/actions/runs/50618755128/artifacts/17363412759)
supplied the [named-solver replay](https://github.com/haoming-luo/agentfem/actions/runs/50619542866)
at `1db9e82e` ([three projects](https://github.com/haoming-luo/agentfem/actions/runs/50619542866/artifacts/17364145845)).
The `[mumps-only]` replay checks only these three; the default replay includes
the cup. Its [40 mm run and restart](https://github.com/haoming-luo/agentfem/actions/runs/50613010723/artifacts/17362632113)
below are from the first build. The cup uses neither the named solver nor
the detached, prescribed-tool predictor.

| Original project | Windows vs macOS PETSc |
| --- | --- |
| NAFEMS creep cylinder | 1433 MUMPS factors. 207 accepted increments to 1,000 h. Max raw stress difference 1.867e-7 MPa across 392 sites. |
| Off-centre press | 211 MUMPS factors. Punch work 4099.2226 vs 4099.1326 N mm on adaptive paths. Separately, 42+96 shared stations with peak restore: max released U difference 3.375e-14 mm. |
| Draw bend | 6802 MUMPS factors and 6327 two-column solves. 70 mm and full release, -16.585345°. 85 matching stations, including all 71 required forming frames. Max 702-point profile difference 5.127e-11 mm. 42 exact frames after 69 mm restart. |
| Square cup | Default LU preserved, no MUMPS calls. 240 frames to 40 mm. Max U / five-layer strain differences 1.035e-12 mm / 6.445e-14. 140 exact post-15 mm frames and tool records. Peak 59.8373 kN. |

The corrected press's maximum released tangent difference was
6.567e-10.
Displacement, cell rotation and all five plastic strain fields were
stationary for all 34 free frames on each installation. For the draw bend,
compare 85 common stations out of 141 vs 111; do not interpolate between
different adaptive unloading stations. The 148 local regression tests
are listed in the numerical record.

All three named projects also ran with only the optional binding hidden.
Each refused with `AFM-FORM-UNSUPPORTED` and published no result. The cylinder's
largest directional relative L2 error was 0.01793% (limit 0.5%).
The additional 30 installed probes, 30 operator checks and 12 retry tests
are not extra standard projects.

**Square cup: cross-platform pass, experimental miss.** This is a
loaded 40 mm draw, not a release simulation. The quarter-model holder
target was 4,150 N (max error 5.822e-7 N).
The active reference areas, moment origins, force, moment, pressure,
penetration, sliding-point counts, work and friction histories were checked
for all three tools. Dx / Dy / Dd were 29.136771 / 29.215978 / 17.587821 mm.
The diagonal projection loss (33.2684 mm) minus material extension
(15.6806 mm) reproduces Dd. It exceeds the
[experimental upper bound](https://www.mdpi.com/2075-4701/12/1/52)
by 1.2778 mm, as in the [earlier study](https://github.com/haoming-luo/agentfem/blob/bc3c6d37988748fd8304f1bae904c1bac1586dd1/evidence/contact/square-cup-055.md).
Reproduce with `python validation/spatial_shell/square_cup.py RUN --require-experiment`;
this strict experimental check should exit nonzero.

Track A readers at `76172a8a` independently reproduced the draw and cup
field errors and checked ten checkpoint payloads for press and cup. Draw
checkpoints were exercised on the Windows host, not included in the download.
For the three nested shell outputs on macOS, the verifier reconstructed the
Windows filename layout in a temporary directory, without changing the
signed records. Retain A's portable path writer (`800fd0a4`) and reference
input checks (`76172a8a`) in the combined build.

### Cross-platform build invariant

The first Windows and Mac packs agreed on 481/529 keys. All 48 differing
keys used the exponential pressure normalization. Substituting just the
adjacent binary64 value (`1.718281828459045` instead of
`1.7182818284590453`) reproduced the Windows set on Mac. Use the nearest
binary64 to exp(1) − 1 for both pressure and stored energy, checked against
80-digit decimal arithmetic. Do not alias mismatched keys. Compare all keys
and group memberships with `verify_portable_results.py --catalogs` and
independently verify each platform's binaries against its own manifest.

### Earlier Mac control · PETSc vs precompiled (JIT and PETSc blocked)

Use the original four projects with one arithmetic thread. The control is a
separate Mac installation with the sequential binding; it is not Windows
evidence. This table predates the lift-off correction; the press tangent
failure above supersedes the original displacement-only conclusion.
No project solver options, meshes, increments or tolerances changed.

| Project | Evidence |
| --- | --- |
| R0027 Test 7 | 1,000 h; 207 accepted of 210 attempts. Radial/hoop/axial relative L2 errors 0.01566% / 0.00683% / 0.01793%, each below 0.5%. All five energy histories and 392 integration points compared. |
| Off-centre press | Original adaptive runs: 84 vs 96 tool records; punch work 4,099.133 vs 4,099.223 N mm. Replaying shared controls with MUMPS on both paths gives a maximum released U difference of 7.17e-13 mm and equivalent strain difference below 2.6e-14 across five layers. |
| Draw bend | All 560 increments to 70 mm, then unloading. Flange angle −16.585345°; 702 released points differ by at most 5.13e-11 mm. 85 common frames of 141 vs 111, including all 71 forming outputs and release. Restart at 69 mm matches 42 frames and the released CSV exactly on the serial route. |
| Square cup | All 240 frames to 40 mm. Maximum holder error below 5.83e-7 N against 4,150 N (limit 0.01 N). Dx/Dy/Dd = 29.136771 / 29.215978 / 17.587821 mm. Maximum differences: U 1.29e-12 mm, five equivalent strains 1.06e-13. The 140 post-checkpoint frames from 15 mm match exactly. Two of three gauges are in range. Dd exceeds the experimental maximum by 1.278 mm; the [strict experimental gate](https://github.com/haoming-luo/agentfem/blob/bc3c6d37988748fd8304f1bae904c1bac1586dd1/evidence/contact/square-cup-055.md) still fails. |

For independent checks run [the installed projects](https://github.com/haoming-luo/agentfem/blob/1146be2a581653ad3462b89a767cd5ddce573d2c/tools/verify_direct_projects.py)
with `windows` or `emulate` and a new output directory. Factor and solve
counters observe the real provider, not the requested policy. The separate
[missing-provider test](https://github.com/haoming-luo/agentfem/blob/ed811eacc18f22a96d988173a377ce45ebc32116/tools/verify_solver_requests.py) blocks only
the binding and checks that all three explicit requests fail without a result.
Use [compare_forming_runs.py](https://github.com/haoming-luo/agentfem/blob/d8e0ace9e9b19d6c24007878d47af698504557ea/tools/compare_forming_runs.py) on pairs of
complete cylinder, draw-bend or cup run directories. Compare the press with
[verify_spatial_path.py](https://github.com/haoming-luo/agentfem/blob/1db9e82e1deee47e9e374aa6dd638ac483040981/tools/verify_spatial_path.py) and `--frozen`.
The frozen schedule is a separate diagnostic, never the original adaptive run.

### Joint integration checklist · A b4e9752f / B 410f35e7

A's integration branch already includes B's computation commit. Reuse
the single factor provider and planar profile implementation. Keep A's
reference-face identity for restart together with B's lift-off correction.
Repeat the following checks against the combined installation:

* Keep B's rank, real precision, matrix size and null-pivot guards. Pass
  the named package through the prepared operator, including after MPC
  reduction. Check the two coupled tool columns and the PETSc path too.
  A missing binding must reject the request before solving. The default
  effective mass solve must continue to work without the optional binding.
* Use one planar profile implementation. Prefer the shared UFL pressure,
  projection, friction and derivative on both runtimes; preserve A's
  independent tangent tests as controls, not an additional execution path.
  A's optional adjacency ordering for default spatial LU is a separate
  performance experiment. Do not apply it instead of a requested package.
* Test the combined wheel and its exact form pack with the unchanged projects.
  Check input digests, solver calls, declared artifacts on the receiving
  host and restored frames. Separate adaptive trajectories from fixed-path
  verification. Never add independent B results to A's older coverage count.

## Prior installed integration · 20 December

[Track A run 50600965079](https://github.com/haoming-luo/agentfem/actions/runs/50600965079)
reported **22/26 full projects verified on Windows**. Of those, 19 could
be reverified from the downloaded inventory. The upload omitted five files:
`history_material` and `thermal_cyclic_creep` need their registered NPZ
checkpoints, and `small_strain_relaxation` needs both checkpoint JSONs.
Collect the files named by each seal, including nested directories, then
run `python tools/verify_installed_archive.py <extracted-inventory>` on
the receiver. It checks the exact run without executing the case. Missing
files fail the check. Do not regenerate seals or count the archive as 22/22.

The Track A candidate at `79ebb494` contained all 567 Python files from its
source, both original Windows extensions and the same 475 kernels as B.
The 490 payload hashes matched. Six complete installed projects passed
63 location-aware checks each against the B Windows and Mac PETSc results
(LE10, shell bending, thermal cylinder, column, cantilever and honeycomb).
Use matching meshes for the honeycomb. This is a subset, not 22 numerical
comparisons. See [identities, per-field errors and missing files](windows_native_056/installed_replay.json).

[Installed B replay 50602833467](https://github.com/haoming-luo/agentfem/actions/runs/50602833467)
used the existing platform wheel directly, without activation, JIT or
developer paths. On the same inputs the Hill48 batch took three points
through C++ and two through the reference return. The combined response
matched the independent 3D return. One ordinary determinant stayed native;
one cancellation-sensitive matrix required LU. Archive these results separately
from merely checking if a module imports.

## Previous B01–B06 · native kernel handoff

**6 complete projects compared directly; a seventh passed after replaying
the same mesh.** The two installed runtimes passed 360 floating-point
array comparisons across those projects, three section checks and eight
independent numerical controls. The 30-project suite separately verified
50 frames and 12 failed-trial/retry pairs per host. All 30 operator values
passed. These results do not establish 26/26 joint coverage.

| Handoff | Immutable reference |
| --- | --- |
| Computation | [f13513b9](https://github.com/haoming-luo/agentfem/commit/f13513b9d4e0873e201866c8332b5779c4f6218b) · [Windows run 50598038482](https://github.com/haoming-luo/agentfem/actions/runs/50598038482) |
| Windows CPython 3.13 x64 | [Input kit 17354133969](https://github.com/haoming-luo/agentfem/actions/runs/50598038482/artifacts/17354133969) · [results 17355506223](https://github.com/haoming-luo/agentfem/actions/runs/50598038482/artifacts/17355506223) |
| Mesh capture only | [e1ed9223](https://github.com/haoming-luo/agentfem/commit/e1ed9223147e502d26573fdf0d4d7c8fa927e19c) · [run 50600236041](https://github.com/haoming-luo/agentfem/actions/runs/50600236041) · [archive 17355855418](https://github.com/haoming-luo/agentfem/actions/runs/50600236041/artifacts/17355855418) |
| Durable evidence | [Hashes, environments, tolerances, outcomes and per-field errors](windows_native_056/core_parity.json) |

The kit is temporary. Its two development wheels still use the 0.5.5
version label. Choose them by commit and digest, not version. The native
extensions are in the platform wheel only. The two wheels and the source
tree matched across 562 Python files. The Windows form binaries total
19,587,072 bytes, excluding the interpreter, packages and native extensions.

The B suite counts **whole projects**, **section probes** and **global
numerical probes** separately. It is not an inventory of the joint installer.
Do not add its totals to Track A's. Use the same input files on both hosts,
not separate Windows examples.

### A mesh is an input, not a solver discrepancy

Both hosts used Gmsh 4.15.2 with the same case and mesh size. The finite
array had 3,466 triangles on Mac and 3,484 on Windows. Independent
generation fails the field-shape gate. Do not interpolate, match by index
or increase tolerances.

Capture both meshes on the consumer using the same kit. Before accepting
the comparison, require that the recorded run reproduces the original
Windows run (observed: all 14 differences zero). Replay the two original
binary Gmsh inputs on Mac, without changing the model or reading any
solution field. The verifier matches the case and mesh digests and checks
the replay against **both** Windows runs. With this input held fixed,
the maximum differences are 4.36e−13 for the periodic Poisson ratios,
4.84e−13 for nodal displacement and 3.01e−13 for the right reaction.
The portable-project handoff should preserve the mesh as well as its
generation recipe whenever pointwise agreement is required.

The six direct comparisons were LE10, the geometrically nonlinear column
and cantilever, shell edge bending, the thermal cylinder and finite-strain
history. The last compares 51 field and checkpoint groups (maximum
absolute difference 2.85e−13). Shell and cylinder benchmarks below are
separate from those six.

### Remaining compatibility work

* Before dd33898e, the three projects requesting MUMPS explicitly refused
  to run with the old no-PETSc kit. Retain that behavior when the native
  binding is missing. See the direct solver controls above.
* The dependency audit (`python validation/portability/audit_dependencies.py`)
  flags 57 of 562 B-branch modules for review, including 19 with module-level
  references. Guarded imports count; these are not 57 failed features. Check
  the integrated tree again because A also owns changes in these areas.
* Keep the tested binaries in the installed wheel. Repeat the dispatch
  probe after any change to the platform wheel or runtime.
* Shared run data should use portable relative paths. For old B artifacts
  only, the verifier reconstructs the sealed Windows filenames in an
  isolated temporary directory on POSIX. It copies the original bytes,
  never rewrites a digest and rejects changed files. A's portable writer
  is the production fix (`800fd0a4`).

### Why the engine changed

* Keep one residual and tangent for both runtimes. Material parameters and
  history are runtime fields, not extra compilation axes. Use the existing
  Newton controller for constrained equilibrium. Check the imposed motion,
  free equations, rejected state and accepted state separately.
* Closing a live XDMF frame on Windows needs a writable file handle when
  flushing to disk. The previous read-only handle failed before publication.
  [The corrected run](https://github.com/haoming-luo/agentfem/actions/runs/50594725370)
  verified the two finite-strain laws and all six global shell probes.
* A matching lock file did **not** guarantee a matching Tet15 signature.
  [Another runner](https://github.com/haoming-luo/agentfem/actions/runs/50596004458)
  refused the operator before solving. Floating-point coefficients in a
  custom element can vary between CPUs. Verify the nodal basis against the
  fifteen explicit polynomials on the 35-point, degree-four interpolation
  lattice (absolute tolerance 1e-13), including ordering and orientation.
  Require the exact local UFL expression on straight-sided cells before
  using either versioned key. Never substitute by node count, weaken an
  operator check or change the expression compiled by FFCx.
* The catalogue has 24 groups with 618 form references but 475 distinct
  kernels. Reuse is by signature, not by example name. No bundled toolchain
  is needed for the consumer. Track cold starts, bytes and actual bindings
  separately from the number of catalogue entries.

### What to verify, and what not to claim

* **History material.** Keep the input project unchanged. For plane-strain
  viscoelasticity and plane-stress damage, compare all 18 accepted frames,
  including the temperature turning points, against the two parts of a
  pause/restart. Compare the full final state, not just the seal. On both
  triangles and quads, a separate patch checks the scalar material recurrence
  and rejects a failed trial before retrying. Fourteen first-Piola signatures
  serve both laws; adding a law with the same weak form needs no new kernel.
* **Shell mechanics.** The three section probes test local updates only. In addition, run actual global equilibrium on P2/CR1 triangles
  and MITC4 quads. Compare a five-layer J2 load/unload path against the
  elastic recovery of 0.375 rad (2% gate); check rejected increments,
  checkpoint restore, and all layers. A two-face slide has force
  (3, 4, −20) and work 0.45 in model units. For three planar tools expect
  (−20, −8, +28) in the normal direction and travel 0.024. Also verify
  rollback when the force target cannot be reached inside travel bounds.
* **Square-cup entry, Mac and Windows.** The untouched 28 × 28 model and
  the original time controls reach the first sampled equivalent plastic
  strain above 1e−7 at 0.151875 mm. With PETSc and on the serial
  installed runtimes, the holder carries 4,150 N and the punch 136.652 N;
  all five layers, tangents, positions and reactions agree. This diagnostic
  does not test the 40 mm profile, unloading or experimental accuracy.
  The full spatial press, draw bend and cylinder projects explicitly request
  MUMPS. Do not silently replace that solver or count an alternative solver
  test as the original project.
* **Axisymmetric creep.** A separate direct-solver probe runs the full
  1,000 h R0027 Test 7 hold with Q6 displacements, degree-12 quadrature and
  eight radial cells. Recompute after restoring a fresh model at a naturally
  accepted time. Check every energy station, final U, stress, creep tensor and
  equivalent strain, plus weighted radial, hoop and axial stress errors below
  0.5%, final relative residual ≤2e−8 and strain estimate ≤5e−4.
* **Periodic cells.** Use the existing rectangular MPC, not a penalty. One
  rank, real continuous Lagrange nodal fields, one unit master per slave,
  matching rectangular sides, no chained or weighted relations. Check each
  pair of faces before mapping corners directly to roots. Keep the full
  residual for reactions; solve and check equilibrium on the independent
  variables. Verify opposing 7 N forces, zero work and the closed-form elastic
  stiffness for ten space/assumption combinations. Report the effective
  periodic and finite specimen ratios separately. The latter is not a
  second estimate of the former.

### Prior off-centre press · Mac and Windows (before native MUMPS)

The original control compared PETSc/MUMPS to a **separate** direct-LU
diagnostic using the same model factory, mesh, five layers, 4 mm punch
stroke, two rollers, friction, retraction and tolerances. The original
project keeps its MUMPS requirement.

| Observed | PETSc/MUMPS | Serial without JIT |
|---|---:|---:|
| Adaptive accepted steps, draw + release | 41 + 42 | 40 + 55 |
| First increment Newton corrections | 19 | 5 |
| Second accepted load fraction | 0.0375 | 0.05 |
| Common-history accepted steps | 42 + 96 | 42 + 96 |
| Common-history peak punch force (N) | −2330.70422 | −2330.70422 |
| Released tool forces (N) | 0 | 0 |

The adaptive paths **do not pass** the strict common-history test.
The first Newton solve crosses the slow-iteration threshold on only one
backend. The differing load histories give a maximum released displacement
difference of 3.01e−5 mm. To isolate integration from step selection,
use the union of accepted stations, retaining the original secant
predictor. Reject further cutbacks. Never interpolate or compare by frame
number. The maximum released difference becomes 3.90e−13 mm and all five
layers agree. Compare each tool's force, moment and work separately;
they have different units. Restore the peak in a fresh model on each path
and check the entire retraction again.

The [Windows replay](https://github.com/haoming-luo/agentfem/actions/runs/50602833467/artifacts/17356288799)
used the [same frozen inputs](windows_native_056/press_stations.json).
Of 165 displacement sites, 64 occupied different rows on the two hosts.
Comparing raw rows suggested a 2.54 mm error. Match displacement, rotation
and section variables by **their own** undeformed positions. Require unique
positions, compare the original coordinates within 1e−12 mm and compare
values without rounding. Never sort by response. The 56 checks cover
loading and release, including the five layers and all three tools.
Maximum differences: released U 3.50e−13 mm, tool force 1.87e−9 N,
moment 7.01e−8 N mm, work 9.78e−11 N mm. Both hosts repeated release from
a freshly loaded peak checkpoint.

For the square cup, 63 checks passed at seating, first draw and first
plasticity (0.151875 mm). Track A's partial output agreed separately on
21 fields at those same three stations. Its 150 s probe saved 25 frames
through 2.222578125 mm. It neither reached the 15 mm checkpoint nor
completed 40 mm. These early controls did not exercise the four complete projects.

### Reproduction

Use the same revision and two clean Mac PETSc prefixes: install
with `AGENTFEM_BUILD_NATIVE=0` for `$pure` and with
`AGENTFEM_BUILD_NATIVE=1` for `$native`. These variables below name their
Python interpreters. Run with assertions enabled. The comparison reader
needs the viewer dependencies.

```sh
work=$(mktemp -d)
"$pure" validation/portability/verify_installed.py petsc "$work/material"
"$pure" validation/portability/verify_stiffness.py petsc "$work/stiffness.json"
"$native" validation/portability/standard_projects.py stage "$work/inputs"
"$native" validation/portability/standard_projects.py petsc "$work/inputs" "$work/standard"
"$native" validation/portability/shell_verification.py petsc "$work/standard"
"$native" validation/portability/periodic_verification.py petsc "$work/standard"
"$native" validation/portability/axisymmetric_verification.py petsc "$work/standard"
forms=$("$native" -c 'from agentfem.backends._compiled_forms import directory; print(directory())')
"$native" validation/portability/build_forms.py "$forms" --cache "$work/jit"
"$native" tools/verify_solver_requests.py emulate
gh run download 50598038482 -n windows-q1-inputs -D "$work/kit"
gh run download 50598038482 -n windows-q1-results -D "$work/windows"
gh run download 50600236041 -n windows-mesh-replay -D "$work/mesh"
"$native" tools/verify_mesh_replay.py petsc "$work/inputs/reentrant_honeycomb" \
  "$work/replay" --replay "$work/mesh"
"$native" tools/verify_standard_parity.py "$work/standard" "$work/windows/standard-results" \
  --replay reentrant_honeycomb "$work/replay" "$work/mesh"
"$native" tools/verify_portable_results.py "$work/material" "$work/windows/evidence" \
  --operators "$work/stiffness.json" "$work/windows/stiffness.json" \
  --catalogs "$forms" "$work/kit/forms-v1"
```

The catalog comparison checks both hosts' own module bytes against their
respective manifests, and matches keys within every group. It does not load
foreign binaries or require them to be byte-identical. For the square-cup
entry diagnostic only, use the same fresh Mac installation as above:

```sh
"$native" tools/verify_forming_entry.py petsc "$work/cup-petsc.npz"
"$native" tools/verify_forming_entry.py emulate "$work/cup-serial.npz"
"$native" tools/verify_forming_entry.py compare "$work/cup-petsc.npz" "$work/cup-serial.npz"
```

A four-run control for the press uses one arithmetic thread. Under the
uncontrolled thread configuration, PETSc alone exceeded the restart
test on small moment components (up to 2.06e−9 N mm absolute difference
among violations). Pin the numerical environment for this comparison;
do not relax the elementwise restart tolerances (1e−10 absolute,
1e−9 relative). The selected setting is for verification, not a production
thread limit.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
p=tools/verify_spatial_path.py
for mode in petsc emulate; do
  "$native" "$p" "$mode" "$work/$mode.npz"
done
for mode in petsc emulate; do
  "$native" "$p" "$mode" "$work/$mode-common.npz" "$work/petsc.npz" "$work/emulate.npz"
done
"$native" "$p" compare "$work/petsc-common.npz" "$work/emulate-common.npz"
gh run download 50602833467 -n windows-installed-probes -D "$work/probes"
"$native" "$p" petsc "$work/fixed.npz" --frozen
"$native" "$p" compare "$work/fixed.npz" "$work/probes/press.npz"
"$native" tools/verify_forming_entry.py compare "$work/cup-petsc.npz" "$work/probes/cup-entry.npz"
```

## Earlier standard projects · five complete, three section-only

**Earlier Track B baseline.** Windows x64 (Python 3.13, no PETSc,
WSL or end-user compiler) and Mac (3.11, PETSc) passed all 130 array checks
across five full projects and three five-layer probes. Each host completed
47,460 native point updates, with no fallback on these paths. The worst
absolute difference in the loading tangent fell to 1.14e-9 for draw bend
and 3.39e-10 for the cup, in model units. No error limit was changed.
The 30-project regression also passed (50 frames and 12 failure/retry
checks per host), as did all 30 operator values. The pure wheel's Python
sources match all 561 Python files in the accelerated wheel.

[Windows run 50588958358](https://github.com/haoming-luo/agentfem/actions/runs/50588958358)
at [917db541](https://github.com/haoming-luo/agentfem/commit/917db541f5dc9e8502f7c69ae3eace340f39e4c3).
[Comparison record](windows_native_056/standard_parity.json) ·
[Windows input kit](https://github.com/haoming-luo/agentfem/actions/runs/50588958358/artifacts/17350737709).
The kit is temporary; the record identifies the lock, both wheels and the
manifest by their digests. Do not select these development wheels by version
label.

[Track A's installed inventory](https://github.com/haoming-luo/agentfem/actions/runs/50581074237)
found eight projects whose **first** blocker was an unavailable form.
A missing kernel did not say whether the rest of the global solver was portable.
The checks below keep the eight original project scripts, not special-case solvers.

| Project | Reusable capability | Independent check or remaining limit |
| --- | --- | --- |
| `elliptic_plate` | Isoparametric Hex27, quadratic displacement, continuous linear stress recovery | NAFEMS LE10 surface S22 at D, displacement, area, balance of force and energy |
| `geometric_elastic_cantilever` | Plane-stress Saint-Venant–Kirchhoff Q2, adaptive dead loading | Both deflections against the independent elastica boundary-value solution at every accepted load; reactions against applied force |
| `geometric_elastic_column` | Same weak form on an imperfect geometry | All 40 stations, 10,700 N final reaction; tip displacement and complete end field |
| `shell_edge_bending` | Flat MITC4 linear shell, distributed edge couple, section recovery | Strain energy 3 N mm; nodal U/UR and cell SF/SM/SQ plus S_SP1, S_SP2, S_SP3 |
| `thermal_cylinder` | Quadratic heat transfer, mapped solid thermal strain, unsmoothed Gauss-point fields | Temperature and radial/hoop stress relative volume L2 each below 1%, force balance below 1e-10 |
| `numisheet93_draw_bend` | P2/CR1 triangle, local translation and five-layer section | Section only. Profile friction history and coupled tool equilibrium remain separate. |
| `numisheet93_square_cup`, `spatial_shell_press` | Quadrilateral section kinematics and five-layer updates | Section only. Spatial tool projection, contact tangent and global tool equilibrium remain separate. |

The two geometrically nonlinear structures share an internal force, its
derivative, and a marked traction integral. Young's modulus and Poisson's
ratio are live inputs, including zero Poisson's ratio. The Q2 residual
removes rigid translation **only** when every use of the displacement
is through its gradient. Corrections use compensated summation. If ordinary
sparse multiplication fails the relative linear check, a compensated defect
and one refinement reuse the same factorization. The correction is tested
in split form at 1e-9. The nonlinear test still acts on assembled equilibrium.
Local scratch values are private to that attempt.

The thermal audit evaluates the same stresses, temperature, reference
coordinates and geometric Jacobian at degree-six quadrature. The radial
formulas remain in the independent benchmark; no radius, boundary
temperature, force target or analytical answer is a compiled kernel.

For the three section checks, the harness intercepts the public shell factory
after the unmodified project constructs its mesh and material. It applies a
specified axial stretch, lateral contraction and director gradient and then
unloads. An invalid intermediate trial must leave all five layers unchanged.
Compare physical sites, F, plastic gradients, equivalent plastic strains,
resultants and tangents at both states. These checks **do not** integrate
punch travel, tool motion, contact forces or springback. They do not add three
completed projects to the 26-project count.

### Operators supplied to the workflow track

Unit-measure affine patches check tension and compression for geometric
stiffness (12 combinations × 2 signs), plane-strain Q2 Neo-Hookean internal
force and derivative (2 × 2), and enriched Tet15 stiffness and internal
force (2). Each is checked against an analytical value at
`atol=1e-12, rtol=1e-11`. These are operator tests, not an eigenvalue,
imperfection or explicit dynamics project pass.

In this earlier pack, 347 of 349 form keys matched the Mac pack. The two
Tet15 keys were target-local. The certified basis lookup above supersedes
that approach.

### Why one green workflow was insufficient

[Run 50587956931](https://github.com/haoming-luo/agentfem/actions/runs/50587956931)
passed the Windows job, but offline parity rejected draw bend and cup.
Windows and Mac admitted different points to the condensed Hill48 return;
a few used a slower 3-D fallback. The loading tangent errors were 1.034
and 1.019 times their existing limits. Do not use that run as the handoff.

For small elastic strains the difference between two metric entries near
one can lose the last Newton correction. With old plastic gradient B,
plastic increment D and Fp = exp(D) B, evaluate

    C - I = Fp^(-T) [(G - B^T B) - B^T (exp(2D) - I) B] Fp^(-1)

after eight Hill iterations, using expm1 and log1p in the same differentiated
equations. The yield switch, residual limit, iteration cap, fallback and
Barlat path are unchanged. Replaying the cup's first 15,680 saved gradients
per host on Mac gave 112/108 fallbacks before and 0/0 after. A separate
1,401-strain sweep reproduced three stalls before and none after;
[the regression](https://github.com/haoming-luo/agentfem/blob/917db541f5dc9e8502f7c69ae3eace340f39e4c3/tests/test_hill_surface_native.py) checks those
states and all six prescribed derivatives at fixed history.

### Same backend, different material arithmetic

The [first run](https://github.com/haoming-luo/agentfem/actions/runs/50584881533)
exhausted the 25-minute consumer budget in the last square-cup section.
It is **not** an accepted handoff. A separate Mac PETSc comparison between
the condensed native update and the Python 3-D return also failed the
cross-route tangent criterion. The worst ratios to the unchanged tolerance
were 4.03 (spatial), 4.87 (draw bend) and 4.51 (cup). Resultants differed by
less than 4.6e-10 in model units.

At the largest loading mismatch of the cup (raw site 332, zero-based),
re-solve transverse equilibrium with fixed initial history and independently
perturb all six in-plane gradient entries of each layer. Extrapolate central
differences of the 3-D nominal force as (4 D(h/2) - D(h))/3 at h=1e-5,
7.5e-6 and 5e-6. Maximum absolute matrix error divided by maximum absolute
reference entry was at most 9.2e-9 for the native tangent and about
4.1e-8 to 5.1e-8 for the Python tangent. This isolates a derivative discrepancy
on that sample, not a force or history discrepancy. Do not certify a mix of
these two paths on the basis of the same-kernel cross-platform run.

### Integration handoff

Track A owns installation, templates and end-to-end workflow checks. Track B
owns the operator catalogue, compiled pack and numerical controls. Use the
last **accepted** pack while the next batch is in progress. Hand off one
commit, run, input artifact and comparison record per batch. Interrupt the
other track only for a breaking contract change or a reproducible blocker;
an in-progress run does not require acknowledgement.

The root wheel stays pure Python for the installer overlay. The Windows
consumer tests that wheel first (30 material/transport projects and 30
independent operator values), then installs a matching platform wheel from
`accelerated/` for the standard projects and additional numerical probes. Only the
builder compiles. The installer that replaces the root wheel does not thereby
acquire the accelerated section path. Recheck the complete inventory using
the integrated wheel; do not add the two branches' pass counts.

For the expanded regression, follow the reproduction steps above.

## Native Windows · material histories and heat feedback

[Run 50580408942](https://github.com/haoming-luo/agentfem/actions/runs/50580408942) tested [f6eb4599](https://github.com/haoming-luo/agentfem/commit/f6eb4599e7d14511c78c9e2df4c038da7465d652).
The [numerical record](windows_native_056/history_parity.json) identifies the
wheel, lock, module manifest, projects and errors. This is a development
build labelled 0.5.5. Reproduce by commit, not by that label.

The builder supplied 248 modules to a different Windows x64 runner.
The consumer installed into a fresh prefix without a checkout, WSL, PETSc or
compiler on PATH. Its validation rejects JIT and compiler launches. Mac ran
the installed PETSc reference. Both used DOLFINx 0.11, float64 and one rank.

Both hosts completed **30 projects**, including seven new histories. Each
used byte-identical `case.py` inputs on both systems. The reader checked
50 frames per host, and 12 projects exercised rejection and retry. Across
the seven new histories the largest absolute differences were 1.16e-16 m
in displacement, 9.37e-9 N in nodal reaction, 1.31e-6 Pa in stress,
1.20e-16 in equivalent creep strain and 2.61e-12 K in temperature.

Each new [creep](https://github.com/haoming-luo/agentfem/blob/f6eb4599e7d14511c78c9e2df4c038da7465d652/validation/portability/creep.py) or
[Maxwell](https://github.com/haoming-luo/agentfem/blob/f6eb4599e7d14511c78c9e2df4c038da7465d652/validation/portability/maxwell.py) project runs for 2 s,
in eight 0.25 s increments. The script uses SI units, a 2 × 1 × 1 mesh
and the ordinary Step interface. These are small verification problems,
not material fits.

| Check | Independent reference | Expected response |
| --- | --- | --- |
| Hex8, 100 MPa hold after elastic preload | Norton rate 0.001/s, E = 200 GPa | Equivalent creep strain 0.002; extension 2.5 mm over 1 m |
| Solve heat, transfer temperature, then hold | Both ends 420 K, interior temperature free; Arrhenius Q = 40 kJ/mol | Creep strain 0.00354619 |
| Heat from creep drives the next material trial | Scalar backward Euler energy balance solved by bracketing, 90% heat fraction | 404.8795 K and creep strain 0.00216866 |
| Heat conduction to 400 K ends | Two linear elements with a consistent capacity matrix; solve the one free temperature | Midplane 400.1125 K; total outflow 0.0017775 J |
| Thermal expansion, constant stress heat capacity | Volumetric capacity 4 MJ/(m³ K), expansion 1e-5/K | 400.045 K; extension 2.50045 mm |
| Tet4 Maxwell, ramp–hold–release at 400 and 420 K | Exact exponential branch update and work integral with WLF shift | Stress at end of hold 0.748689 and 0.684150 MPa; residual stress after release −0.174911 and −0.160236 MPa |

The table rounds for display. [Acceptance code](https://github.com/haoming-luo/agentfem/blob/3cb970927c55d5539d52a0bf62f9057c6e9efab0/validation/portability/history_verification.py)
uses unrounded references at each time. The heated bar and insulated hold
exercise temperature-dependent flow. The cooled case isolates conduction
by setting activation energy to zero. Only the expansion case has a nonzero
thermal expansion coefficient. These checks address the chosen discrete time
steps, not convergence as the time increment tends to zero.

At every accepted time, compare the nodal displacement and reactions and all
stress, strain and branch states by physical location. Use the original per-component
limit: absolute floor + 1e-8 × the largest reference magnitude of that component
in that increment. Floors: 1e-12 m, 1e-12 strain, 1e-3 Pa or J/m³, 1e-5 N and
1e-8 J. Temperature uses 1e-8 K absolute. Both thermal balance and free thermal
residual must be below 1e-8 relative.

In all seven cases, interrupt the sixth increment **after** recording energy.
In each of the three feedback cases also exhaust the coupling iteration budget
in the third increment. Require the previous state back, then exact array equality
on each host between the retry and the uninterrupted path. Use tolerances, not
bitwise equality, between hosts. XDMF carries the final state; the eight
windows are compared separately from the recorded histories.

Reproduce with the [installed control](#installed-project-macos-control-056-experiment)
and the Windows `windows-q1-results` artifact from this revision:

```sh
python tools/verify_portable_results.py "$WORK/control" "$WORK/windows-results"
```

The reader checks script fingerprints and saved data, without executing a
downloaded case. Artifact storage is temporary; use the pinned revision and
the lock hash in the record to repeat the workflow.

**Additional Mac-only check.** The [nonuniform reference](https://github.com/haoming-luo/agentfem/blob/ce4d8d3583cb504c572f5cd53d72a40fce6935f4/tests/test_creep_heat_nonuniform_reference.py)
uses a 10 K initial temperature variation, cold ends, lateral restraint,
temperature-dependent flow and thermal expansion. PETSc and precompiled
serial both passed. At 32 cells and 512 windows, the peak station error
was 0.01335 K (0.134% of 10 K; limit 1%). Cell-average relative L2 errors
were 0.381% for creep strain (limit 2%) and 0.214% for stress (limit 1%).
The change between successively finer meshes fell from 0.403% to 0.101%
(8, 16, 32 cells with 512 windows). The change under time refinement fell
from 0.286% to 0.146% (128, 256, 512 windows on 32 cells). These are
differences between refinements, not a claim that the combined error fell
at every mesh size. This was not one of the 30 Windows projects.

**Startup note.** macOS PETSc does not use the serial pack. In a separate
Mac emulation with fresh copies of the 248 modules, the guarded doctor
exceeded 120 s. A simultaneous loader probe took 245.9 s. On another fresh
copy, ten sampled libraries averaged 1.34 s just to load, versus 0.0016 s
on a second process; hash checks averaged about 0.0011 s on the first.
These are host-specific observations under load, not timings for Windows.
Keep the cold-start issue separate from numerical parity; do not extend the
timeout or skip integrity checks. A repeat with the same deadline took 1.37 s for doctor and
passed all 30 projects. The installed Mac PETSc control took 0.47 s for doctor.

## Earlier native Windows · nonlinear equilibrium and plasticity

[Run 50576571648](https://github.com/haoming-luo/agentfem/actions/runs/50576571648) tested [74a37793](https://github.com/haoming-luo/agentfem/commit/74a37793042b7cabe40f96ff34f03998300263d2).
The [comparison record](windows_native_056/nonlinear_parity.json) includes
the package hashes, runtime versions, case digests and numerical differences.
The development wheel retains the 0.5.5 distribution label. Use the commit
and wheel hash to identify this experiment, not the version string.

A Windows x64 builder produced 154 precompiled modules, including
6 cell expressions (3,244,032 bytes in all). The consumer used
a fresh prefix without PETSc, WSL, compiler on PATH, source checkout or JIT.
Mac used PETSc on the same project files. The hosted run does not replace
a clean Windows desktop install. Both use DOLFINx 0.11, float64, one rank.
Each ran 23 projects through check, run, inspect and verify. Mac then
rechecked the seals and opened all 43 frames from each host with the
viewer reader, without importing the solver.

The [J2 case](https://github.com/haoming-luo/agentfem/blob/0ccb18f75458a2bc92bed707f938e70ed5b993be/validation/portability/j2.py) is a 1 × 0.2 × 0.1 m solid
with E = 200 GPa, ν = 0.30, initial yield 200 MPa and linear isotropic
hardening 10 GPa. No backend import or platform branch is needed. Run Tet4
and Hex8 with prescribed extension, then with traction. On **each host**:

| Accepted step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Axial stress (MPa) | 100 | 200 | 210 | 0 | 210 | 220 | 110 | 0 |
| Extension (mm) | 0.5 | 1 | 2.05 | 1 | 2.05 | 3.1 | 2.55 | 2 |
| Equivalent plastic strain (×10⁻³) | 0 | 0 | 1 | 1 | 1 | 2 | 2 | 2 |

Independent check: for this tensile history, p is the nondecreasing
plastic strain, ε₁₁ = σ/E + p, transverse plastic strain = −p/2, and the
support resultant is −0.02 σ. At the second release the specimen retains
2 mm of extension. The hardening energy is 400 J, plastic dissipation
8,000 J. At every step compare the full tensors at material points and
the nodal fields by coordinates, not by row number. Check the work
balance on the extension-controlled path.

**Largest absolute differences, Windows vs Mac PETSc:**

| Displacement (m) | Nodal reaction (N) | Stress (Pa) | Plastic strain | Equivalent plastic strain | Energy (J) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1.29e-16 | 3.54e-8 | 4.38e-6 | 1.25e-16 | 1.25e-16 | 5.55e-10 |

The gate uses the [existing tolerances](https://github.com/haoming-luo/agentfem/blob/fc67175df81313678715862c328e95fa9309befb/validation/portability/solid_verification.py):
absolute floor + 10⁻⁸ times reference scale per component, separately
for each accepted step. Floors are 10⁻¹² m or strain, 10⁻³ Pa, 10⁻⁵ N
and 10⁻⁸ J. Require 10⁻¹² m absolute coordinate agreement. The history
check reads 6,144 point samples per host (32 states, 288 or 96 points).
Only the final state is in each J2 XDMF file; the detailed histories are
from instrumented replays of the same locally generated project.

**Rejection is part of the test.** Before accepting step 6, separately
force a plastic increment above the allowed limit and exhaust one
Newton correction. Check exact restoration of displacement, loading,
trial and committed state, stress, tangent and accepted energy records.
Remove the artificial limit; the retry must match the uninterrupted
history exactly on that host. These limits belong to the test harness,
not the project. This is in-memory rollback, not checkpoint transfer.

The [nonlinear diffusion case](https://github.com/haoming-luo/agentfem/blob/0ccb18f75458a2bc92bed707f938e70ed5b993be/validation/portability/reaction.py)
checks a separate path: −0.1 Δu + 2u³ = 2(1+x)³ with u = 1+x on both x
ends and insulated transverse edges. The exact field is 1+x. Require
maximum nodal error and final residual norm below 10⁻¹⁰. One forced
iteration must leave the initial field intact and produce no completed
result; a fresh attempt must match the uninterrupted solve. Newton and
SNES need not take the same number of iterations.

**Reproduce:** use the [installed control instructions](#installed-project-macos-control-056-experiment)
and the matching Windows results directory with
[the comparison tool](https://github.com/haoming-luo/agentfem/blob/c9cdb5729d62ca356bbca82494226328cab0797c/tools/verify_portable_results.py). The tool
reads data, never executes transferred scripts. Use the recorded revision
for historical results. For solver boundaries and extending the catalogue,
see [the dependency map](portable_solver_boundaries.md).

A separate Mac emulation run exceeded the 120 s doctor timeout once in
a fresh prefix. The repeat passed all checks with the original timeout.
A new copy took 12.8 s to load the 154 modules in isolation; the initial
timeout could not be reproduced. This affects confidence in cold-start
time, not the independent Windows or PETSc measurements.

## Earlier native Windows · 18 projects, 38 frames per host

[Run 50573136626](https://github.com/haoming-luo/agentfem/actions/runs/50573136626)
tested [fc67175d](https://github.com/haoming-luo/agentfem/commit/fc67175df81313678715862c328e95fa9309befb).
One Windows x64 machine built the wheel and 116 distinct FFCx extensions
(2,482,176 bytes of extensions). A second installed into a fresh prefix.
No checkout, WSL, PETSc, compiler on PATH or JIT was used on the consumer.
The Mac ran the installed PETSc control and a separate serial control.
Python 3.13.18 on Windows and 3.11.15 on Mac used DOLFINx 0.11.0, one rank
and real float64. This is a **development build** with the 0.5.5 version
string. [Per-project inputs, errors, package hashes and timings](windows_native_056/element_parity.json)
identify the tested artifacts.

All 18 scripts matched byte for byte. Both hosts ran check, run, inspect
and verify. After transfer the Mac verified the manifests, opened all
frames with the viewer reader without solver imports, and compared fields
by location and cell incidence. Maximum absolute **Windows versus PETSc**
differences by group:

| Mechanical projects | U (m) | S (Pa) | Force (N) | Moment (N m) | Energy/work (J) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tet4, Tet10, Hex8, Hex27 tension | 1.53e-18 | 1.59e-7 | 3.73e-9 | 4.75e-10 | 2.43e-14 |
| Tri3, Tri6, Quad4, Quad9 tension | 4.74e-19 | 5.68e-8 | 1.11e-8 | 2.48e-9 | 7.86e-14 |
| Four plane controls below | 9.44e-16 | 5.58e-5 | 7.63e-7 | 6.77e-7 | 1.89e-10 |

- Linear geometry, first- or second-order displacement. The 3D block has
  1.6 MPa axial stress, 20 µm extension, −32 kN support force and 0.32 J
  strain energy. The checks include transverse contraction, full stress,
  strain and Mises, not only the tip value. The largest relative free
  residual in the 12 mechanical runs was 1.43e-12 or less. Uniform tension
  is a patch check, not evidence for curved geometry or bending accuracy.
- Four transient heat cases: maximum difference 1.31e-12 K over all nodes
  and six frames, 4.10e-12 in thermal content (SI). On triangles and
  tetrahedra the insulated body heats at 120 / 8 = 15 K/s. On bilinear and
  trilinear meshes the sine mode decays by the discrete consistent-mass
  backward Euler factor. This is an independent **discrete** solution.
  One matrix assembly served five solves per case. The balance check includes
  the heat removed at fixed-temperature faces; it is not a zero residual
  test there. Two steady walls differed by at most 3.10e-11 K.
- Cubic displacement and quadratic temperature requests failed with
  `AFM-FORM-UNSUPPORTED`; free translation failed with `AFM-SERIAL-SINGULAR`.
  No failed project published a result. A clean desktop is still a separate gate.

To replay this earlier run, check out its recorded revision first.
Use the installed PETSc control below and unpack the Windows results
artifact. In a fresh Python process with the viewer dependencies, run
[`tools/verify_portable_results.py`](https://github.com/haoming-luo/agentfem/blob/c9cdb5729d62ca356bbca82494226328cab0797c/tools/verify_portable_results.py):

```sh
python tools/verify_portable_results.py "$WORK/control" "$WORK/windows-results"
```

Check the final JSON line for `verified: true` and `candidate: windows`.
See [solver boundaries](portable_solver_boundaries.md) before extending the pack.

## Earlier native Windows trial · same mechanical projects on macOS and Windows

[Run 50570817287](https://github.com/haoming-luo/agentfem/actions/runs/50570817287)
tested [2372e476](https://github.com/haoming-luo/agentfem/commit/2372e4761dfe28c8f19d9196ee23c701dcdd45f1).
A Windows x64 builder produced 31 FFCx modules (482,816 bytes). A second
Windows host installed the locked stack and wheel in a fresh prefix, without
a checkout. No WSL, PETSc, compiler on PATH or JIT calls. Windows used
Python 3.13.18 and SciPy sparse LU; the Mac control used Python 3.11.15
and PETSc. Both ran DOLFINx 0.11.0, real float64, one rank. The development
wheels still report 0.5.5. Use the revision and [saved evidence](windows_native_056/solid_parity.json)
to identify the tested build, not the version string.

Both hosts ran the installed CLI: init, check, run, inspect and verify.
Each pair had byte-identical input scripts. The default static-solid case
was unchanged. The comparison matched nodal coordinates, cell connectivity,
field records and time before testing each component against the
[predefined tolerances](../portable_projects.md#numerical-admission-tests).
These are maximum absolute differences, not errors against continuum theory.

| Project | U (m) | Cell stress (Pa) | Reaction (N) | Moment (N m) | Energy/work (J) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plane strain, 20 × 4 Q1 | 4.72e-16 | 2.79e-5 | 3.82e-7 | 3.39e-7 | 4.72e-11 |
| Double traction | 9.44e-16 | 5.58e-5 | 7.63e-7 | 6.77e-7 | 1.89e-10 |
| P1 plane stress, imposed motion | 4.88e-19 | 1.20e-7 | 2.00e-8 | 9.71e-9 | 1.23e-12 |
| Two tractions + body force | 4.81e-16 | 2.85e-5 | 3.69e-7 | 3.29e-7 | 4.91e-11 |

- The beam clamp supplied +200,000 N vertically and +200,000 N m about
  the origin. Doubling traction doubled displacement and reaction and
  quadrupled strain energy (42.73026547 to 170.92106188 J).
- Independent tension check: 1.6 MPa on an 80 GPa strip with Poisson
  ratio 0.25 gives axial strain 2e-5 and transverse strain −5e-6.
  A 0.1 mm support translation changes support work to −16 J. Applied
  work 19.2 J plus support work leaves 3.2 J of strain energy.
- Independently tagged top and end loads plus a horizontal body force
  require (−20,000, 210,000) N and 207,000 N m. This exposed a PETSc
  assembly issue: separate tag sets must share one integration table.
  Regression tests cover reused marker numbers and overlapping loads,
  including two ranks on macOS.
- Maximum Windows free residual relative to the lifted load: 1.43e-12
  or less. The unsupported P2 request and missing triangular heat form
  returned `AFM-FORM-UNSUPPORTED`; a free vertical translation returned
  `AFM-SERIAL-SINGULAR`. None published a completed result.
- Both heat controls passed again. All six Windows manifests verified
  after transfer to macOS. The viewer reader loaded U, UMAG, S, E,
  MISES or Temperature as appropriate without importing solver modules.

To repeat the six-project trial at 2372e476, use [the Windows workflow](https://github.com/haoming-luo/agentfem/blob/dd33898ebd25c523cea2112fe18481948e24178a/.github/workflows/windows-native-forms.yml)
and the installed PETSc control below. Unpack the Windows results artifact
into a fresh directory. Run from the same source revision:

```sh
python validation/portability/solid_verification.py "$WORK/control" "$WORK/windows-results"
```

## Earlier native Windows heat trial · two hosts, one unchanged project

[Run 50567725416](https://github.com/haoming-luo/agentfem/actions/runs/50567725416)
tested [97e060bc](https://github.com/haoming-luo/agentfem/commit/97e060bce8d4a73effa1ec3aa83d424f0f6de1fe).
The first x64 Windows runner built the wheel and three FFCx extensions.
The second used a different prefix, no checkout, no WSL and no compiler
on PATH. Python 3.13.18, DOLFINx 0.11.0 without PETSc, Intel MPI (one
rank), real float64, SciPy 1.18.1 sparse LU. Doctor reported no C
compiler, JIT unavailable and the installed forms available. The test
rejected calls to FFCx JIT and compiler launches in the worker.

| Grid | Max error vs analytical (K) | Hot-edge error (W) | Max difference vs Mac PETSc (K) | CLI run (s) |
| --- | ---: | ---: | ---: | ---: |
| 30 × 6 | 5.32e-11 | 9.81e-10 | 3.10e-11 | 1.233 |
| 17 × 6 | 1.17e-11 | 1.19e-10 | 5.06e-12 | 1.173 |

The timings cover one instrumented CLI run each, not installation or a
speed comparison. Both passed the original 1e-8 K and 1e-7 W gates.
The triangular variant returned exit 1 and `AFM-FORM-UNSUPPORTED` with
no completed result. This admission covers only the matching Q1 steady
diffusion/convection forms, not arbitrary UFL or mechanical problems.

On macOS, the downloaded Windows manifests passed `verify`. Both case
hashes and cell incidence sets matched the controls below. Reference
coordinates agreed within 4.45e-16 m. The viewer's PyVista reader opened
all 217 + 126 temperatures from the relocated XDMF/H5 pairs without
importing DOLFINx, PETSc or MPI. A probe through the transferred
`result.json` reported 400 K at display node 0 on the 30 × 6 grid.

Retained from the run (text normalized to LF): [measurements](windows_native_056/measurements.json),
[form signatures and binary digests](windows_native_056/manifest.json),
[221-package environment lock](windows_native_056/win-64.txt).
The **development wheel**, SHA-256
`3c7cf69e4bda41c1da5382e6d856a06cbc0cada4de8b62c117f6e75a3eff9b50`,
still embeds the 0.5.5 version. A published 0.5.5 wheel cannot replace it.
The lock alone is not an installer. The three extensions total 53,760
bytes and must be distributed separately from the portable project.

**Open gate:** on a clean Windows 11 x64 standard account without a
developer kit, WSL or Python, record first installation, start from a
Chinese directory with spaces, repeat offline after install, and read
back the saved field. Hosted Windows CI cannot demonstrate the absence
of an installed SDK or prove the desktop onboarding experience.

## Why keep DOLFINx

- [DOLFINx 0.11 installation](https://github.com/FEniCS/dolfinx/blob/v0.11.0/README.md#installation):
  the Windows Conda route is beta. PETSc is absent and normal just-in-time
  compilation (JIT) needs Visual Studio. The
  [conda-forge recipe](https://github.com/conda-forge/fenics-dolfinx-feedstock/blob/main/recipe/recipe.yaml#L177-L198)
  installs Windows compiler **activation**, not a working compiler.
  Intel MPI and MPI-enabled HDF5 remain in this dependency graph even for
  one process. Qualify the bundled runtime, not a random launcher on PATH.
- The [official Poisson and elasticity example](https://docs.fenicsproject.org/dolfinx/v0.11.0/python/demos/demo_pyamg.html)
  assembles a SciPy-compatible sparse matrix and solves in serial. Use
  [SciPy's direct solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.spsolve.html)
  as the small-system reference before adding a preconditioner.
- [Form creation](https://raw.githubusercontent.com/FEniCS/dolfinx/v0.11.0/python/dolfinx/fem/forms.py):
  `compile_form` calls JIT; `create_form` binds an already compiled form.
  [Expression evaluation](https://docs.fenicsproject.org/dolfinx/v0.11.0/python/_modules/dolfinx/fem/function.html#Expression)
  can trigger JIT again. The [C++ Poisson build](https://github.com/FEniCS/dolfinx/blob/v0.11.0/cpp/demo/poisson/CMakeLists.txt)
  illustrates build-time FFCx generation, not a ready-made Python installer.

## One build, two heat solves · ran on macOS arm64

From the repository root in a DOLFINx 0.11 environment with a compiler:

```sh
python -B validation/portability/precompiled_heat.py
```

This development probe requires a source checkout and a compiler on the build
host. One child builds the two Q1 forms. Only its extension modules are copied to a
private temporary directory. The build cache is removed before a fresh child
binds the forms to new meshes, facet sets and constants. The consumer raises
if `dolfinx.jit.ffcx_jit` is called. Both children must exit normally.

For the [standard heat problem](https://github.com/haoming-luo/agentfem/blob/b082215c/src/agentfem/templates/steady-heat/case.py),
heat flux in W/m² is `q = 100 / (1/k + 1/25)`. At distance x metres,
`T = 400 − q x/k` in K. Check every node and the hot-edge reaction against
`0.2 q` W. Maximum allowed absolute errors: 1e-8 K and 1e-7 W.

| Cells | k, W/(m K) | Cold edge, K | Max temperature error, K | Heat rate error, W |
| --- | ---: | ---: | ---: | ---: |
| 30 × 6 | 45 | 364.2857142857 | 2.03e-11 | 5.46e-10 |
| 17 × 6 | 15 | 337.5000000000 | 7.62e-12 | 8.43e-11 |

Same host and interpreter: CPython 3.11.15, DOLFINx/Basix/FFCx 0.11.0,
UFL 2026.1.0, CFFI 2.0.0, mpi4py 4.1.2, NumPy 2.4.6, SciPy 1.17.1.
PETSc support was present. This isolates reuse; it does not test a PETSc-free
build, Windows DLLs, installed AgentFEM or field export. The probe uses
version-specific form bindings. Never load binaries supplied by projects.

## Installed project · macOS control (0.5.6 experiment)

Built the Python wheel with optional native accelerators off. Built the
FFCx pack separately, installed it at `<prefix>/share/agentfem/forms-v1`,
and ran the installed CLI from outside the checkout. The projects used
Chinese names with spaces. Both paths ran doctor, init, check --runtime,
run, inspect and verify. XDMF/H5 readback checked every node; the serial
route also checked the hot-edge reaction. Limits: 1e-8 K, 1e-7 W.

| Nodes | k | Max error PETSc (K) | Max error serial (K) | Serial reaction error (W) |
| ---: | ---: | ---: | ---: | ---: |
| 217 | 45 | 2.28e-11 | 2.44e-11 | 5.88e-10 |
| 126 | 15 | 6.88e-12 | 7.45e-12 | 8.15e-11 |

The same template ran unchanged on both paths (SHA-256
`ac395b4a877decc1d1859239c81fff65e3e854d5a37303a0057ca2c3d83bb545`).
The second case changes only the mesh and conductivity (SHA-256
`8828312d653187201e2cd3304772c9fe25440e6f97ef917fbf70760ab61931c8`).
Match nodes by reference coordinates, not rank-local row number; compare
cell incidence in this order. The PETSc/serial maximum nodal differences
were 2.10e-12 and 1.14e-12 K. The original 217-node project also ran
through the installed CLI on two PETSc ranks. The saved geometry agreed
within 3.34e-16 m and the field within 3.59e-12 K of the one-rank PETSc
control; both connectivity and the case hash matched. `verify` checked
publication integrity separately from these numerical comparisons.

This Mac has
PETSc installed: the serial test blocks the Python bindings and JIT
and emulates a non-PETSc DOLFINx build. It is **not** a Windows result.

Reproduce in a disposable prefix with the matching wheel installed:

```sh
python validation/portability/build_forms.py "$PREFIX/share/agentfem/forms-v1" --cache "$CACHE"
python validation/portability/verify_installed.py petsc "$WORK/control"
python validation/portability/verify_installed.py emulate "$WORK/serial"
```

Use fresh paths; PREFIX is the active interpreter's sys.prefix. The
[Windows experiment](https://github.com/haoming-luo/agentfem/blob/dd33898ebd25c523cea2112fe18481948e24178a/.github/workflows/windows-native-forms.yml)
transfers the locked stack, installed-use wheel and compiled forms to a
second runner. Its `windows` mode checks the actual PETSc-free build.
Hosted runners include developer tools: removing those from PATH and
blocking JIT tests the execution path, not first installation on a blank PC.

## Solver comparison · exploratory, not a release fixture

On the same Mac, a separate one-process calculation used the
[static-solid template inputs](https://github.com/haoming-luo/agentfem/blob/b082215c/src/agentfem/templates/static-solid/case.py):
210 displacement DOFs, plane strain, Q1, E = 210 GPa, ν = 0.30.
DOLFINx block assembly converted to CSR, zero-clamp free DOF elimination
and SciPy `spsolve` were compared with PETSc `preonly` + LU for the same
weak form. Maximum absolute component 0.427423972 mm, energy 42.73026547 J,
vertical reaction 200,000 N. Maximum displacement difference 2.41e-17 m;
energy difference 1.97e-11 J. These observations motivate the installed
comparison; do not use them as an independent reference for the physics.

## Windows package resolution · simulated from macOS

Conda-forge `win-64` dry run, Mamba 2.5.0. These are research commands for
a POSIX host, **not user installation instructions**. The virtual Windows
version is scoped to this command. Use a fresh unused prefix.

```sh
CONDA_SUBDIR=win-64 CONDA_OVERRIDE_WIN=10.0.22631 mamba create \
  --dry-run --platform win-64 --no-rc --override-channels -c conda-forge \
  --prefix /tmp/agentfem-check-only-win-3.13 --json \
  python=3.13 fenics-dolfinx=0.11 numpy scipy h5py mpi4py matplotlib-base \
  python-gmsh packaging 'pyvista>=0.46' 'trame>=3.12,<4' 'trame-vtk>=2.10,<3' \
  'trame-vuetify>=3,<4' 'imageio>=2.31' 'imageio-ffmpeg>=0.4.9'
```

Repeat for ordinary CPython 3.11, 3.12, 3.13 and 3.14. All four resolved.
This checks the selected dependencies, not the AgentFEM package, native
accelerators, installation or DLL loading. Use matching `__win` metadata;
a misleading missing `__unix` error in the initial cross-solve was not
evidence against a Python version. The 3.13 core dependency resolution was also checked
with Conda. Preserve actual locks and hashes before qualification.

| CPython 3.13.18 resolution | Packages | Sum of package bytes |
| --- | ---: | ---: |
| As above, MKL | 248 | 550,248,173 |
| Same including viewer, add `libblas=*=*openblas` | 248 | 437,140,633 |
| Baseline without the last six viewer requests | 220 | 539,682,985 |

Sum `actions.LINK[].size`; this includes packages already in a local cache.
It is **not** installed size or final installer size. Index contents change.
Both baseline and no-viewer solutions included Qt and VTK. Compare OpenBLAS
and MKL at fixed thread counts before cutting user-facing tools. Measure
numerics, solve time, cold startup and the actual delivered bytes.

**Python decision:** retain 3.11 compatibility, qualify standard x64 3.13
first, keep 3.12 as the fallback candidate and 3.14 as a probe. Do not force
working projects to upgrade. [CPython support dates](https://devguide.python.org/versions/)
extend to October 2027, 2028, 2029 and 2030 respectively for 3.11–3.14.
The [DOLFINx recipe](https://github.com/conda-forge/fenics-dolfinx-feedstock/blob/main/recipe/recipe.yaml#L6-L10)
uses a 3.12 stable ABI for newer compatible builds. This explains the
`py312` package name under 3.13; it does not apply to every extension.
[FFCx's Windows cache key](https://github.com/FEniCS/ffcx/blob/v0.11.0/ffcx/codegeneration/jit.py#L116-L136)
includes the extension suffix. Build for each supported target and validate
binary identity; do not distribute a developer's cache.

## What would change the decision

A clean Windows host must accept the packaged forms without a developer
toolchain, bind the changed inputs and recover fields and balances. Check
the actual [hosted image inventory](https://github.com/actions/runner-images/blob/main/images/windows/Windows2025-Readme.md)
before using CI results: preinstalled tools can hide missing dependencies.
A missed form, DLL conflict, incompatible ABI or unexpected compiler invocation
blocks the native default. Record the first failure and the exact artifact.
The [acceptance sequence](../portable_projects.md) remains open.
