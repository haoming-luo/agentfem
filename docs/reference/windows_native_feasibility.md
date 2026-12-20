# Native Windows feasibility · what has actually been tested

**2026-12-20 · research for the [portable project plan](../portable_projects.md)**.
Native Windows **passed installed tests for elasticity, heat, nonlinear
diffusion, J2, creep, viscoelasticity and creep heat feedback**. This is a
development branch, not a release. The current supported Windows installation
route remains [WSL2](../windows_agent_installation.md).

## Standard projects · five complete, three section-only

**Accepted for integration on Track B.** Windows x64 (Python 3.13, no PETSc,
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

347 of 349 form keys match the Mac pack. The two Tet15 keys are target-local.
Basix includes floating-point coefficients and entity transformations in a
custom element's signature. The enriched space is constructed by quadrature,
not by copying a named element. Resolve the exact local UFL key against
the corresponding installed target pack. Never substitute a Mac key in
a Windows manifest. The two Q2 stress-stiffness keys match on both targets.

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
[the regression](../../tests/test_hill_surface_native.py) checks those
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
`accelerated/` for the five structures and three section probes. Only the
builder compiles. The installer that replaces the root wheel does not thereby
acquire the accelerated section path. Recheck the complete inventory using
the integrated wheel; do not add the two branches' pass counts.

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
gh run download 50588958358 -n windows-q1-results -D "$work/windows"
"$native" tools/verify_standard_parity.py "$work/standard" "$work/windows/standard-results"
"$native" tools/verify_portable_results.py "$work/material" "$work/windows/evidence"
```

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

Each new [creep](../../validation/portability/creep.py) or
[Maxwell](../../validation/portability/maxwell.py) project runs for 2 s,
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

The table rounds for display. [Acceptance code](../../validation/portability/history_verification.py)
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

Reproduce with the [installed control](#installed-project--macos-control-056-experiment)
and the Windows `windows-q1-results` artifact from this revision:

```sh
python tools/verify_portable_results.py "$WORK/control" "$WORK/windows-results"
```

The reader checks script fingerprints and saved data, without executing a
downloaded case. Artifact storage is temporary; use the pinned revision and
the lock hash in the record to repeat the workflow.

**Additional Mac-only check.** The [nonuniform reference](../../tests/test_creep_heat_nonuniform_reference.py)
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

The [J2 case](../../validation/portability/j2.py) is a 1 × 0.2 × 0.1 m solid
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

The gate uses the [existing tolerances](../../validation/portability/solid_verification.py):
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

The [nonlinear diffusion case](../../validation/portability/reaction.py)
checks a separate path: −0.1 Δu + 2u³ = 2(1+x)³ with u = 1+x on both x
ends and insulated transverse edges. The exact field is 1+x. Require
maximum nodal error and final residual norm below 10⁻¹⁰. One forced
iteration must leave the initial field intact and produce no completed
result; a fresh attempt must match the uninterrupted solve. Newton and
SNES need not take the same number of iterations.

**Reproduce:** use the [installed control instructions](#installed-project--macos-control-056-experiment)
and the matching Windows results directory with
[the comparison tool](../../tools/verify_portable_results.py). The tool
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
[`tools/verify_portable_results.py`](../../tools/verify_portable_results.py):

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

To repeat the six-project trial at 2372e476, use [the Windows workflow](../../.github/workflows/windows-native-forms.yml)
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
[Windows experiment](../../.github/workflows/windows-native-forms.yml)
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
