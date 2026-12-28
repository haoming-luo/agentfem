# AgentFEM · Cast3M engineering verification

Use an installed AgentFEM to reproduce an observable, not just an exit
code. [Release gates](../../docs/product_roadmap.md) · [Input inventory](inputs.csv)
· [Installed results and open differences](evidence/2026-12-28/README.md).

The 0.6.3 inventory starts with 78 earlier decks and 86 additions. These
are inputs, not independent physical problems or passes. New batches belong
to this release. Identify a deck by path **and digest** at
[Cast3M 66c53ced](https://github.com/cast3m/cast3m/tree/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi).
A same-name archive can have a different specimen, material or history.

## Next 71 inputs

[Assignments](extension.csv) split the 71 inputs left after the first
15 additions: 24 platform, 47 tester 001. Each input appears once.
`assigned` indicates responsibility, not a verdict. The [follow-up
receipt](evidence/2026-12-28/extension.md) covers 13 additional inputs.
[Mixed quadratic conduction](mixed_heat/README.md) brings platform coverage
to 14/24. Ten finite-volume decks still require their specified flux schemes.
[Installed checks and batch 11](evidence/2026-12-28/mixed-fracture.md)
record 13 of the 47 tester assignments, including the failed frequency check.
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
diagnostic are separate runs.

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
