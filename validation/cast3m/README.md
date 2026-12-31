# AgentFEM · Cast3M engineering verification

Use an installed AgentFEM to reproduce an observable, not just an exit
code. [Release gates](../../docs/product_roadmap.md) · [Input inventory](inputs.csv)
· [Installed results and open differences](evidence/2026-12-28/README.md).

The 0.6.3 [acceptance ledger](ledger.tsv) closes intake at batch 16:
78 earlier decks and 86 additions. These are inputs, not independent
physical problems or passes. Identify a deck by path **and digest** at
[Cast3M 66c53ced](https://github.com/cast3m/cast3m/tree/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi).
A same-name archive can have a different specimen, material or history.

[Installed replay and release exceptions](evidence/2026-12-31-freeze/README.md)
records the tested revision, paired run IDs, Windows coverage and failed
comparisons. Use this record for the release decision, not the deck count.

### Reading the ledger

Each line points to a frozen receipt. `checked` means the listed model
checks held **within that receipt's scope**. It is not a paired Cast3M
run or a platform certification. `rejected` retains failed measurements.
The assignments identify the intake, not the person who signed off.

| Receipt | Decks | How to find the evidence |
| --- | ---: | --- |
| installed | 140 | [Project:variant](evidence/2026-12-30-observations/installed.tsv), 142 paths. Read the failed names as well as the verdict. |
| control | 1 | [ther4](evidence/2026-12-30-traces/installed.json), regular Q2 only. |
| joint | 13 | [Project:nominalbase](evidence/2026-12-30-joint/mac-058711e8.json), 14 projects, including two for vibr11. |
| rebuilt-grid | 10 | [Cell heat](evidence/2026-12-30-joint/cell-heat.json), by deck name. No original grid claimed. |

Semicolons separate paths. The other four installed paths are the
alternative `cea` history, `limitT3` and `mixed` diagnostics, and an
auxiliary cantilever. None adds an input. Keep the limitT3 stress rejection
separate from testICT3. The [trace review](evidence/2026-12-30-traces/README.md)
retains the ther3 and dyna8 discrepancies. Run
`python -m pytest -q tests/test_cast3m_ledger.py` to check the freeze and joins.

## Review the editable model

Use the [writing guide](../../docs/guide/case_writing.md) and the
[136 source reviews](evidence/2026-12-29-writing/README.md). The scores
measure what a reader can establish about the model, not agreement with
a reference. Keep the source digest, excerpt, change and open limitation.
The card reader never imports a case or assigns points by counting keywords.
For new [input reviews](../../docs/guide/case_writing.md#explicit-engineering-inputs),
inspect environment dependency signals from `audit_library` and trace any
aliases, launchers and local helpers. The scan covers direct references in
`case.py` only; it cannot establish whether a value changes the physics.
See the [installed recheck](evidence/2026-12-30-observations/README.md)
for the earlier 136 projects, the three open discrepancies and the
[earlier edits](evidence/2026-12-29-editability/README.md) for the
individual changes and deliberate wrong inputs.

## Ownership of the last 71 inputs

[Assignments](extension.csv) split the 71 inputs left after the first
15 additions: 24 platform, 47 tester 001. Each input appears once.
`assigned` indicates responsibility, not a verdict. The [follow-up
receipt](evidence/2026-12-28/extension.md) covers 13 additional inputs.
[Mixed quadratic conduction](mixed_heat/README.md) brings platform coverage
to 14/24. The [ten cell-centred heat controls](evidence/2026-12-30-joint/README.md)
use reconstructed grids, not original-mesh results. Nine meet the stated
numerical tests; one mixed-boundary problem misses both physical criteria.
[Installed checks and batch 11](evidence/2026-12-28/mixed-fracture.md)
record the first 13 tester assignments. The six tester batches (11–16)
now account for all 47 assigned inputs: 13 + 7 + 7 + 7 + 6 + 7. These
are **not** 47 original-reference passes. The [batch 15](https://github.com/haoming-luo/agentfem/commit/7ab8ac19bcc5ac2f739b2cc8ddbc2c9a4dcd6e49)
and [batch 16](https://github.com/haoming-luo/agentfem/commit/d09b2338da6269976ac8447db69823fff2007186)
operators are integrated on the independent branch. See the [installed
replay](evidence/2026-12-30-joint/README.md) for 14 projects on 13 inputs.
Two vibr11 models share one input. A separate cantilever and external
PSCOH comparison do not add Cast3M inputs. See the [thermal and modal
follow-up](evidence/2026-12-30-traces/README.md) for the reviewed decisions.
The [six archive investigations](diagnostics/README.md) are separate from this count.

## Reproduce a check

Copy a project directory outside the repository. Run these commands there
with the installed macOS/Linux PETSc environment. Use new IDs for new runs.
Use `--require-claim NAME` for each required observable. Plain `verify`
checks the files, not the scientific conclusion.

```bash
agentfem check
agentfem run --run-id base --require-verified --json
agentfem run --run-id shift --require-verified --json -- --delta 2.0
agentfem run --run-id omitted --require-verified --json -- --omit-xy
```

These commands apply to [equ_chaleur2D](equ_chaleur2D/README.md) and
[equ_chaleur3Dtet](equ_chaleur3Dtet/README.md). The last run should **exit 3**:
the boundary condition deliberately omits a mixed term. The modified field
must match the *wrong* boundary problem, while the original check must fail
on QUAF alone. Reopen the three run directories with
`python check_patch.py 2 BASE SHIFT OMITTED` (use 3 for the tetrahedra).
The reader in this directory checks the stored topology and temperatures
against the inverse rigid motion, independent of the solver's DOF order.

[Conduction](conduction/README.md) has different controls. It tests
matching faces, flux direction and the difference between a cell source
and a continuous nodal coefficient. Compare support power before interpreting
a small temperature error. The original hybrid solid and the conforming
diagnostic are separate runs. See the [installed discrepancy audit](diagnostics/installed-discrepancies.md)
for the prism integration fix, modal selection and near-incompressible patch.

## Review a project and its distributed copy

Run `python -m validation.cast3m.audit_library --projects DIR_A DIR_B` on
directories containing a case or their immediate project folders. Select
one revision per name. The report separates import-qualified calls from
receiver methods; neither is proof of a call at runtime. Investigate
single-use APIs, repeated blocks and local numerical work using the
[five review questions](../../docs/reference/benchmark_architecture.md).
Do not merge independent references into production helpers.

Run `python -m validation.cast3m.audit_library SITE/benchmarks --distribution`
on the bilingual download library. The stricter check is for this library's
self-contained projects: explicit run, independent claim and publication;
no private imports, benchmark delegation, direct vector management or
checks erased by Python optimization. Check the manifest, code and ZIP
together. Media-only entries are counted separately. This is a static
screen: unpack and run against the identified wheel before delivery.
Report physical acceptance and migration differences separately.

### Replay the downloads with one installed wheel

Use a clean environment with the wheel already installed. In the software
checkout, unset PYTHONPATH. Use a separate, absent directory for each run.
The projects run outside this checkout. Run only reviewed projects: the
audit is not an isolation mechanism for executing untrusted Python.

```bash
python -m tools.check_cast3m_downloads SITE/benchmarks WHEEL NEW_DIRECTORY --jobs 2
python -m validation.cast3m.compare_downloads PREVIOUS_DIRECTORY NEW_DIRECTORY
```

First verify the installed files against the wheel, then open each ZIP, check,
run with `--require-verified` and verify the saved identity and evidence.
The second command uses an earlier complete receipt with the same projects.
It also accepts table-only cases, checks the declared criteria and output
structure, compares saved fields and numerical tables, and lists iteration
residual differences separately. Compare signed modes without silently
flipping their orientation. Passing a migration check does not demonstrate
agreement with an external solver.

See the [review sequence and installed evidence](evidence/2026-12-29-joint/README.md)
and [DYNA8 frequency selection](diagnostics/dyna8/README.md).

## Add a batch

1. Pin the input and identify the physical family. Record analysis route,
   load support, initial state, element interpolation and boundary conditions.
2. Before solving, specify the measurement location, component, units, time,
   sign, reference, absolute or relative limit and whether equality passes.
   Keep the deck, archived values and additional independent checks separate.
3. Have a second reader predict an input change. Run the base, changed
   input and a failing control. Publish the exact run ID and reopen the
   fields. Record unknowns and unsupported paths, not just passed checks.
4. For migrations use `python -m validation.cast3m.compare_fields BASE NEW`
   from the checkout on paired batch roots with run manifests and point
   archives. It checks matching layout and values, not physical accuracy.
   A changed discretization needs a physical comparison instead.

The inventory records reference identities, not permission to distribute
external decks. The runnable examples in this directory are independent
models. The original nine-batch and tester 001 delivery directories are
not bundled here. Until the remaining models and reports are available,
do not describe the inventory as a packaged or certified benchmark suite.
