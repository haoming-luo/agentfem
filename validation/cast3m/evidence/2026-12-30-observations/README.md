# Installed models and observations

Tested on macOS arm64, CPython 3.11, DOLFINx 0.11.0, one process except
where noted. One wheel built from the source distribution of
`0df0db27d6e847306345c65a7856a7479b6f41ab` (0.6.3.dev0), SHA-256
`17afbe157329d858639f404360d2d69f47662178d987443652f066e1119ac6b3`.
Download inputs: [agentfem.com at 05ef9558](https://github.com/haoming-luo/agentfem.com/tree/05ef95581b8184aba060f849df57885f879990ce/benchmarks).
These are installed AgentFEM runs, not a new execution of Cast3M.

## Original inputs

[146 runs](installed.tsv) cover 136 projects. The denominator is projects
with **all** original checks accepted, not decks, modified inputs or solver
exits. 133/136 projects, 143/146 runs, 662/671 scientific checks and 20/20
runtime checks passed.

| Source | Projects accepted | Runs | Checks passed |
| --- | ---: | ---: | ---: |
| Download ZIPs | 75/75 | 75 | 266/266 |
| In-tree validation | 9/10 | 20 | 144/147 |
| Independent review copies | 49/51 | 51 | 272/278 |

* `conduction/ther3`: original point checks pass; convection power and
  two interface profiles fail. The [split interface](../2026-12-28/README.md)
  and regular Q2 control cannot clear the original checks.
* [dyna8](../../diagnostics/dyna8/README.md): only the first of six
  frequencies meets the original strict 1% criterion.
* `limitT3`: the pure triangle misses the peak mean stress target.

The 75 downloads also matched the previous installed comparison
(`5ce3b26b`): 1,038 quantities, 317 histories and 366 field records,
including 2,916 numerical arrays. Historical illustration versions on
the website are separate from download verification.

## Changed inputs

[Replay index](replayed.tsv): use set, project and variant together.
Result digests identify an output, not a transferable solver checkpoint.
An input refusal has an execution record but no accepted result.

* `edits`: same 36 projects and [edits](../2026-12-29-editability/runs-followup.tsv).
  36 baselines, 57 accepted changes, 48 expected verification rejections,
  eight input refusals and two reproductions of the old `test_pres_cham`
  false positive. The latter two are not passes for the current source.
  All 990 prior checks kept their criteria and outcomes. Two extra checks
  on each of five mixed-heat runs test the load distribution.
* `controls`: 39 additional records on eight projects, including nine
  baselines. 21 accepted, 18 rejected as intended. See the
  [translated supports and flux checks](blind.tsv) and
  [changed loads and material controls](off-design.tsv). In the balanced
  redistribution test, 80 W and both first moments (40 and 160 W·m)
  remain correct. One equivalent Q8 nodal heat rate is wrong by 8/3 W;
  only `flux_nodal_error` rejects this input.
* The three tables of original and changed runs contain 336 references
  to 320 different execution records, including eight input refusals.
  Baselines overlap. Neither number counts independent physics problems.

The six additional study groups in the earlier comparison were also
replayed: 30 accepted inputs, 15 expected rejections, no differences in
297,465 numeric values. These include repeated inputs; do not add them
to the project count.

## Sampling and restart

For a portable heat-reaction checkpoint at 0.5 s, resuming with the wrong
wall failed before advancing. With the original wall the 1→2, 1→4, 2→1
and 2→4 rank continuations matched uninterrupted histories to within
7.75e-13 W (absolute limit 1e-10 W). This does not imply portability of
arbitrary user callbacks.

[Recorder benchmark](../../../../tools/benchmark_motion_history.py):
run with the installed interpreter, one BLAS thread, also under
`mpiexec -n 2` and `-n 4`. Four spatial probes on 14 × 10 × 6 Hex8 cells;
60 channels, 201 frames. Each pass checks the entire analytic trajectory.
The table gives milliseconds per warmed frame: median of ten means per
revision across two processes launched in A/B/B/A order, taking the
slowest rank and excluding the first frame, field updates and I/O.

| Ranks | 84f5d1f4 | 0df0db27 |
| ---: | ---: | ---: |
| 1 | 0.613 | 0.101 |
| 2 | 1.820 | 0.172 |
| 4 | 5.297 | 0.444 |

The maximum absolute error was 4.45e-15 or less. Shared host, concurrent
tests. These are observation costs, not whole-solve speedups or evidence
that adding ranks improves this small problem.

An extra repeatability check on a translated GMRES heat solve exceeded
1e-14 in two of 28 development trials (up to 1.60e-14); all 28 met
the physical tolerances. The final installed recheck also met that extra
criterion. Do not infer bitwise repeatability of iterative solves.

## Installed recheck

Rebuilt from `75c40edc8bb5aeecec0d0ad23a3ca917609c17d2`, wheel SHA-256
`9b836602754143b16cdddc1a3c5cb6d3b48212a0e92182de75d64a5cc4019526`.
[Download sources](https://github.com/haoming-luo/agentfem.com/tree/9c04e0e4d66d035286982d74cab4377b1e6bab35/benchmarks).
Join [the new run IDs and result hashes](recheck.tsv) to [the original
table](installed.tsv) on project and variant. The 146 input scripts, arguments,
check counts, verdicts and failed names matched. The three outstanding
projects remain outstanding.

* 75/75 downloads, 266/266 checks. Compared to the installed `94c0bcac`
  replay, all 2,916 field arrays, 1,038 quantities and 317 histories matched.
  The other 71 runs matched the first wheel on all 3,954 HDF5 arrays.
  Twelve GMRES scalar entries in `equ_chaleur2D` varied by at most 1.78e-15.
* Two first-use reviewers, restricted to installed help and project files
  on the first wheel, independently modified six models. Increasing the
  width by 50% in `Contact3Djeu` gave a force
  ratio of 1.499999999858 at unchanged mean stress. Doubling E in `elas1`
  halved displacement and correctly failed the original reference. Three
  edits retained the reference and three were rejected. All twelve baseline
  and changed runs reopened by ID. The recheck wheel also exposes
  `spaces.InputNodeMap` to API discovery.
* A live pause must not restore a path-dependent ledger. A rejected J2
  update now reaches increment 8 at 0.008 s, instead of replaying increment 7
  at 0.007 s. Retry matches uninterrupted history. A heat restart restores
  exactly once. Failed observations still block continuation.

An earlier archive run had 31 failures: 19 tests required Git provenance,
seven used incomplete field doubles, and five caught the live ledger replay.
All 31 test IDs passed on the installed recheck in a Git worktree (67 affected
files: 1,087 passed, 54 skipped). A separate seven-file run including the
new heat check passed 137 tests each on two and four MPI ranks. This is
targeted revalidation, not a complete final-suite or cross-platform claim.
