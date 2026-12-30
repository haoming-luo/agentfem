# 0.6.3 · combined installed checks

**Numerical revision:** [54b4ee2c](https://github.com/haoming-luo/agentfem/commit/54b4ee2cd9a692d82c6f66eda00aadbc0b8d63de). The first joint comparison used [058711e8](https://github.com/haoming-luo/agentfem/commit/058711e87d9ebfd36219dd77d0fbc8d957dd1d06).
The [original deck list](../../inputs.csv) binds names to SHA-256 digests.
A passing model check, agreement across backends and a paired Cast3M
execution are different claims. No same-input Cast3M 2026 run was available.

## Boundary and packaging retest

After the first comparison, disconnected heat domains now select their
own temperature reconstruction. Conflicting face and vertex prescriptions
on one component fail early. On a strip with T(0) = 1 and
q(L) = −α k T(L)/L, α = 1 has no solution; α = 0.5 gives T(L/2) = 1.5.
The regression varies dimensions and conductivity and checks both results.
Signed exchange remains supported. These are general boundary checks,
not adjustments to the mixed test.

[Final Mac installation](macos-54b4ee2c.json) and [final Linux installation](linux-54b4ee2c.json):
14 projects, 45 claims each, compared to 058711e8 on the same host.
All 141 readings, 19 attachments and four operator reports reproduced.
With the wheel imported from the isolated environment, 71 serial tests
and two groups of 109 and 13 tests under two MPI ranks passed. The latter
group includes collective rejection of rank-local modal input drift. These
counts include single-communicator checks; the cell solves remain serial.

The installed command `agentfem capabilities --api finite_volume.solve_mpfa --json`
also resolves `finite_volume.solve_diamond` and `finite_volume.solve_symmetric`
when the function name is substituted. The [two-cell sign check](../../../../docs/guide/cell_heat.md)
gave 2.75 and 2.25; reversing the flux gave 3.25 and 3.75. Both solve the
algebraic equations. Only the first satisfies the specified loading.

## Batches 15 and 16

Six plus eight projects cover **13** source decks (two models of vibr11).
Test engineering supplied frozen projects, claim limits and negative controls.
The platform replay installed fresh wheels in isolation, checked the run named
`nominalbase`, never `latest`, and did not edit the references.

- [Mac arm64](mac-058711e8.json) and [Linux x86-64](linux-058711e8.json):
  14/14 nominal runs, 45/45 declared checks on each platform. Linux was an
  isolated amd64 container on an arm64 host. Review the per-quantity records,
  not a comparison of file hashes alone.
- The broader [Mac replay](mac-14.json) on **46a7bfc2**, the first integrated
  build, recorded 86 runs. 64 accepted; 20 half-load changes and two conflicting
  drilling restraints rejected. Of 306 decisions, 266 passed and 40 deliberately
  exceeded the limit. All matched the expected decision. [Linux](linux-14.json)
  independently checked the nominal set. The 72 controls are not retitled as
  fresh tests of 058711e8.
- A project check is not a blanket engineering tolerance. LE3 is a
  local diagnostic; elas14 uses a mixed triangle rather than DST. The PR15
  pressure exercise covers only the elastic branch. Do not infer nonlinear
  hardening, arbitrary contact fields or complete external reference parity.

The [paired table](nominal-deltas.json) joins all 141 quantity rows
(217 scalar components) by batch, project, run, name and unit. The maximum
frequency difference is 5.18e−8 Hz or less. The largest dimensionless change
is 7.68e−5 on the Q8 wall factor, approximately 3.16e−10 relative. The table
describes the differences, not fresh tolerances.

Three input fingerprints differ across hosts. In the three vibration
models, all 25,600 integer cell connectivities and all wave counts agree,
but vertex coordinates differ by up to 1.39e−17 m. In vibr14_3d, two
laminate stiffness blocks differ by at most two floating-point spacings.
Within each modal pair the largest subspace angle was 3.96e−9 rad or
less. Keep distinct cache identities. Do not round inputs to reuse results.

### First use

Two new readers independently predicted, ran and reopened three projects
each. The [batch 15 predictions](first-use-15/predictions.md) and
[measurements](first-use-15/first-use-batch15.md) cover drilling work,
bending and hydrostatic response. The [batch 16 predictions](first-use-16/predictions.md)
and [measurements](first-use-16/batch16-first-use.md) cover buckling,
thermal contact and modal scaling. All twelve solves and integrity checks
completed. Three deliberately changed inputs failed their original
scientific claims. Both agents used project files and CLI help without
inspecting AgentFEM source code.

## Platform boundary

[The final four installed reports](platforms-54b4ee2c.json) all use
54b4ee2c. Both native Windows installs resolved 673 kernels in 85 modules.
All five Windows jobs passed: package, two normal installs and two clean
standard-user installs without a compiler or WSL.
Relative to the Mac result, the largest absolute change in the FV error
was below 3.75e−13, the order change below 7.03e−10 and the spectrum
change below 5.14e−11 Hz. The acceptance scripts also check wrong-input
controls. [Native builds](https://github.com/haoming-luo/agentfem/actions/runs/52766188768)
and the [targeted Linux CI](https://github.com/haoming-luo/agentfem/actions/runs/52767430608)
are separate from the complete macOS/Linux project runs.

[The initial four installed reports](platforms.json) refer to 058711e8.
[Windows CI](https://github.com/haoming-luo/agentfem/actions/runs/52761597021)
built the native Conda package. Both conda-forge and TUNA installs and both
fresh user checks passed. The four-way comparison covers ten FV controls,
laminate work, dead and follower pressure, mixed heat and pressure checks
and a constrained, shifted brick spectrum. All nine poles agree. Only one
of six dyna8 theory comparisons passes; numerical parity is not theoretical
agreement. The two dead-load misses are required negative controls.

The full 14 projects were **not** run on Windows. The separate Mac no-JIT,
no-PETSc checks cover [three shell projects](mac-portable-shells.json),
[three modal projects](mac-portable-modes.json) and
[flam3](mac-portable-flam3.json). The latter used a supplement to the old
pack. The new [build plan](https://github.com/haoming-luo/agentfem/commit/693035b76ed85dfb646796ba5ffa6730c45822d1)
includes both whole forms and each integral. Four missing entries covered
Q8 shells and Q1 mean dilation. No missing key may fall back to JIT.

Seven other projects remain unqualified on the Windows route:

- elas14 and both LE3 projects: nodal loads, triangle or warped shell
  forms and result projections.
- elas10 and testIC20: curved geometry, projected wedges, thermal
  loads and integration-point outputs.
- Both formation_pasapas_4_solution variants: face-region audit, normal
  integrals and rectangular temperature-to-displacement bindings.

Do not substitute a different element, a dense eigensolve, or a less
restrictive assembly mode to clear these cases.

## Reproduction

Use a clean installation from the indicated commit. From the repository
root, with no source checkout on the Python import path, run the installed
checks below. Replace `petsc` with `windows` on the native build. Give each
environment a separate destination; archive the JSON before comparing.

```bash
python validation/portability/verify_shell_patches.py petsc shell_patches.json
python validation/portability/verify_brick_modes.py petsc brick_modes.json
python validation/portability/verify_mixed_patches.py petsc mixed_patches.json
python validation/portability/verify_volume_heat.py petsc volume_heat.json
```

Use the same scripts with `--compare` followed by all report paths for
that check. For mixed patches use `compare_mixed_patches.py` followed by
the paths instead. A successful comparison means the decisions match;
it does not convert any failed physical criterion into a pass. The
project receipts list the frozen input hashes. The complete project
directories and paired external runs are not part of this evidence pack.

## Finite-volume checks

[Full levels, source digests and controls](cell-heat.json). The names below
follow the `equ_chaleur` prefix. Geometry is reconstructed. The two thin
sectors are generated directly from the deck formulas. There is no claim
of vertex-for-vertex agreement with a CEA run.

| Suffix | Cells in scoring order | Final error | Strict upper limit | Fitted order | Physical criteria |
| --- | --- | ---: | ---: | ---: | --- |
| `2D_VF` | 22 / 88 / 352 / 1408 | 0.00027048 | 0.001 | 1.8858 | Met |
| `2D_VF2` | 224 / 896 | 0.00030000 | 0.001 | 2.1046 | Met |
| `3D_VF2` | 750 / 1296 | 0.0052984 | 0.01 | 1.9707 | Met |
| `2D_VFcyl` | 26 / 27 / 28 / 29 | 0.00072672 | 0.01 | 2.0157 | Met |
| `3D_VFcyl` | 26 / 27 / 28 / 29 | 0.00072672 | 0.01 | 2.0156 | Met |
| `VF2_dirneuvfsym` | 30 / 120 | 0.0019099 | 0.004 | 1.9216 | Met |
| `3D_VFSYM` | 48 / 384 / 1296 / 3072 / 6000 / 10368 | 0.0057327 | 0.016605 | 2.0491 | Met |
| `3D_VF` | 384 / 1296 / 3072 / 6000 | 0.0025913 | 0.01 | 1.9294 | Met |
| `3D_VFconv` | 384 / 1296 / 3072 / 6000 | 0.0032454 | 0.01 | 1.9584 | Met |
| `VF2_dirneummixte` | 14 / 56 | 0.014196 | 0.004 | 1.3515 | Missed both |

The five diamond tests use a volume-weighted RMS and the maximum
cell-balance defect per volume. The other five tests check the second
linear correction without adding it to the scored solution; 2D uses
area-weighted RMS, 3D relative L₂. The algebraic bound is 1e−5 on every
level. Fit the log-log polyline by continuous least squares as in
[`@POMI`](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/procedur/%40pomi.procedur).
The two square diamond orders must exceed 1.5, the three other diamond
orders 1.1. The five multipoint orders must round to two.

### Why one result stays open

The [source audit](mixed-boundary.md) distinguishes the heat flux
actually assigned on the bottom segment from the flux computed from
the stated exponential temperature. Keeping everything else constant
and changing only this term gives RMS 0.00228 but order 0.72. That
diagnostic still fails and does not replace the scored case. With the
exact temperature on every boundary, the [five-grid diagnostic](mixed-sensitivity.json)
falls from 0.00242 to 0.0000099. Neither test identifies the remaining
error uniquely. Obtain original vertices, connectivity, boundary
subsets and a paired run before drawing a solver conclusion.

The four-node grids are reconstructed, not digitized CEA output.
The vertex reconstruction uses the adjacent cell ring. The radial
cases apply the executed chord flux. The 2D symmetric test fixes the
coarse triangle connectivity before refining to avoid platform-specific
tie breaking. The cube uses a conforming six-tetrahedron split. These
choices are visible in [the mesh generators](../../../portability/volume_grids.py).
No Galerkin result is credited as a finite-volume solution. Reversing the
sign of the flux or source still gives an algebraic solution; independent
checks reject both.
