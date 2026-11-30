# Larger-mesh execution confirmation

Purpose: check that the already admitted thermal batching / accepted-trial /
solve-local preparation changes remain useful when sparse assembly and linear
solves dominate more strongly. This is not a composite-contact benchmark and
not a stronger material calibration claim.

Freeze the existing `tools/profile_thermal_creep.py` restrained Arrhenius
creep/heat fixture, unchanged material, boundary and nonlinear tolerances.
Use 8,000 Hex8 cells and sixteen accepted windows for the larger screen,
subject to a single pilot confirming a reasonable memory footprint on this
32-GiB host. Use 512 cells/sixteen windows as the smaller anchor. No distributed
creep heat is implied. Keep both BLAS and OpenMP thread counts at one.

Compare the frozen thermal-batch `44c415ef` installation with the final
lifecycle/participant candidate, not against an intentionally slow artificial
loop. Use alternating A1/B1/B2/A2 fresh-process blocks with one warm-up and
three independent full solves per block. Keep construction and warm-up times
in the report. Run timing only after numerical regressions and other heavy
work finish. Record package/file identity and all individual observations.

Admission: matching accepted/attempted counts; final displacement, temperature,
stress, tangent and internal-state values at relative 1e-10/absolute 1e-12
where appropriate, with stress/tangent absolute scales explicitly reported;
unchanged heat/energy acceptance. Report reduction against baseline medians
with sample spread. Any consistent slowdown above 5% requires investigation;
do not alter physics or iteration thresholds to recover a speed claim.
No additive combination of the earlier percentage improvements.

Stop or reduce the pilot size if resident memory exceeds 8 GiB or one solve
exceeds ten minutes; keep the failed resource screen. A reduced screen must
be labelled with its actual size, not presented as the 8,000-cell result.

## Backend selection is a separate experiment

The 8,000-cell preflight spends a one-second stack sample entirely inside
PETSc's `MatLUFactorNumeric_SeqAIJ_Inode`, rather than Python material updates.
The sample is diagnostic and is not a timing replicate. This installation's
implicit default chooses PETSc's own serial LU. PETSc documents that its default
factor package depends on the registered packages/build, so a missing explicit
package is not a portable promise of MUMPS:
[PCFactorSetMatSolverType](https://petsc.org/release/manualpages/PC/PCFactorSetMatSolverType/).

If the original preflight reaches its fixed limit, retain that timeout and
use 512/1,728 cells for the unchanged-backend confirmation. Separately exercise
the existing public `solvers.direct_solver(package="mumps")` policy on 512 and
8,000 cells, with the same physics, tolerances and A/B/B/A repetition budget.
Run both code versions with the same explicit backend. Additionally compare
the final candidate's 512-cell continuous accepted paths across the two
backends, including stress, temperature, internal variables and energy.
Do not compare a timed-out 8,000-cell run with a completed one as an exact
speed ratio, and do not change the library's default selection from this probe.
The existing measurement tools accept `--factor-solver` and record the policy.
Separately captured accepted paths also inspect the actual PETSc factor type
while each prepared owner is alive. Older baselines without that surviving
owner report `null`, not a guessed package. This observation is outside timing
replicates and does not change the configured policy or convergence test.
Observed-path records distinguish solve-plus-snapshot time from compressed
array writing. A small phase record is written before compression so a bounded
process failure can be attributed without confusing I/O with factorization.
These diagnostic times are not substituted for unprofiled timing repetitions;
the controller's original resource limits remain unchanged.

The original default-backend preflight completed within its limit: 557.998 s
for the solve, sixteen accepted windows in sixteen attempts, and about
1.29 GiB peak resident memory. It therefore proceeds to the originally frozen
8,000-cell confirmation, without substituting a smaller mesh. The one-second
diagnostic sampling belongs only to this preflight, not the timing blocks.
Individual completed timing repetitions are retained outside the timed solve
so a later external timeout cannot erase their limited evidence.

Also verify checkpoint continuation across an operational backend change in
both directions (default selection to explicit MUMPS, and reverse). Use the
existing coupled fixture with eight windows and a pause at t=1 s; compare
against uninterrupted execution under the receiving policy. Displacement,
temperature and creep states retain relative 1e-10 / absolute 1e-12 gates;
stress uses relative 1e-10 / absolute 1e-5 Pa for zero-component roundoff;
all coupled heat-history channels retain 1e-8 relative/absolute agreement.
Do not change or bypass checkpoint identity. This is a separate acceptance
check, not included in the already completed whole-source test count.

## Reproduction

The retained local run used a bounded temporary controller. Its reusable
counterpart accepts installation paths rather than embedding a developer's
filesystem. On an otherwise idle Linux/WSL/macOS machine, from the scientific
Python environment:

```sh
python tools/confirm_thermal_creep_scale.py \
  --baseline /path/to/baseline/site-packages \
  --candidate /path/to/candidate/site-packages \
  --output /path/to/new-evidence-directory
```

Add `--factor-solver mumps` for the separate backend experiment. The pilot uses
one solve; each subsequent A/B/B/A block uses one warm-up plus three fresh-state
solves. Time limits remain 600 s for the pilot/one accepted path and 2,400 s per
timing block; sampled process RSS is capped at 8 GiB. The controller retains
logs, process exits and partial repetitions on failure. It does not change an
installation or submit CI. Thread settings affect only its child processes.
The full 8,000-cell default-backend comparison can take several hours; this is
an explicit performance experiment, not part of ordinary onboarding.

Five lightweight tool checks pass: external-cache match/missing/change and
path-boundary validation, child success/failure capture, and timeout cleanup.
The first restricted-host invocation denied `ps`, so both process-sampling
tests failed before sampling. Repeating with host process-read permission
passes unchanged tests; both reports are retained as
`2026-11-30-evidence-tools{,-host}.xml`. No FEM solve is involved in these
checks. Process sampling permission is a requirement of this optional runner,
not a new requirement of ordinary simulation execution.

The comparator checks reject empty or unconverged histories, matching NaN
arrays and scalar broadcasting across a missing field shape. The optional tighter state comparison is
an additional requirement: it does not replace the original absolute 1e-8 K
temperature bound. This prevents a relative tolerance at 400 K from silently
relaxing that bound. See `2026-11-30-final-tool-policy-source.xml`; these checks do
not alter the frozen physical fixture or the numerical candidate.

The two-direction backend-change checkpoint checks pass in both source and
the frozen isolated installation. The latest tool, figure and policy impact
counts are retained in
`2026-11-30-final-tool-policy-{source,installed}.xml`. These are additional
impact checks, not additions to the historical full-regression test counts.

## Default-backend confirmation

All timing blocks and complete accepted-path comparisons pass, with normal
process exits. Each version has six measured solves per mesh after separate
warm-ups. Baseline/candidate medians are 5.032197/4.037077 s on 512 cells
(19.775% less) and 591.667201/557.382429 s on 8,000 cells (5.795% less).
The larger baseline samples span 591.293–592.412 s; candidate samples span
557.038–557.482 s. Every timed solve accepts all sixteen windows in sixteen
attempts and 64 outer iterations.

The larger observed baseline path takes 590.857 s for solve plus snapshots,
and 7.159 s for compressed array writing; its whole process exits within the
original 600-second limit. Snapshot collection and compression remain excluded
from the unprofiled solve timings above. After all timing blocks finished,
small supplemental policy/tool tests and documentation checks ran alongside
the candidate's separately observed path; that path's diagnostic time is not
used as a performance replicate. Neither physical gates nor resource caps
were relaxed.

The larger candidate's accepted-boundary observations report `petsc` for both
mechanical and thermal factor solvers. The baseline reports `petsc` for heat
and `null` for its already-released mechanical owner; the pilot stack, rather
than that null value, identifies the default mechanical factor implementation.
All compared field arrays and heat/energy channels are exactly equal between
these two code revisions on the 8,000-cell fixture. This exact equality is an
observation for this case, not a cross-platform bitwise requirement.

For a direct backend timing comparison, additionally alternate the **same**
frozen final candidate on 512 cells: default/MUMPS/MUMPS/default, one warm-up
and three measured full solves per process, identical thread/physics settings.
Keep all individual times and compare the existing candidate accepted paths
across backends using both original and additional state gates. This compact
confirmation is separate from comparing two code revisions under one backend.
When the 8,000-cell MUMPS paths are available, apply the same cross-backend
state/history gates there too; this adds no new solver run or relaxed bound.
Larger default-versus-MUMPS timing observations come from sequential experiment
batches, not alternating backend trials, and must be labelled accordingly.

## Explicit MUMPS confirmation

The unchanged public direct-backend option passes the same code-revision
A/B/B/A protocol. At 512 cells, baseline/candidate medians are
3.531824/2.945307 s (16.607% less); at 8,000 cells they are
113.992089/102.432337 s (10.141% less). Larger baseline samples span
113.532–114.542 s; candidate samples span 101.934–102.729 s. All sixteen
windows are accepted in sixteen attempts and 64 outer iterations. Both mesh
sizes pass the complete code-revision state, heat and energy comparisons.

The same final candidate also passes cross-backend comparisons at **both**
sizes. At 8,000 cells, maximum absolute temperature difference is 1.14e-13 K,
stress difference is 9.02e-7 Pa and tensor-scale stress difference is
2.37e-14; original componentwise and additional state gates both pass.
These are roundoff-sized differences under the declared bounds, not identical
floating-point arrays. Existing checkpoint continuation across backend policy
changes is verified separately above.

Default/MUMPS medians on the final 8,000-cell candidate are 557.382/102.432 s
in separate experiment batches. This demonstrates a useful measured option
on this installation, not an alternating backend ratio, an automatic default
change, or a performance promise for another mesh/platform. The current
explicit composite problem has no comparable implicit factorization stage.

The final same-code, alternating 512-cell backend confirmation records medians
4.028733 s (default) and 2.935629 s (MUMPS), a 27.133% reduction. Six measured
solves per policy follow independent warm-ups. Default samples span
3.988–4.047 s and MUMPS samples span 2.921–2.963 s. The separate accepted-path
checks above retain original state, heat and energy gates. No automatic
backend choice or extra installation work is introduced.

Compact records live in `evidence/creep/2026-11-30-scale-default/`,
`2026-11-30-scale-mumps/` and `2026-11-30-backend-confirmation/`. Complete arrays,
the frozen wheels, ordinary installed projects and source-controller snapshots
are retained outside Git at workspace-relative
`outputs/agentfem-051-closure-20261130/`; its manifest records hashes and original
temporary locations. Original evidence contents are not rewritten after moving.
