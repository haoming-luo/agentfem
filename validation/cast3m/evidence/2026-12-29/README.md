# Cast3M public API and distribution audit · 2026-12-29

[Call map and source hashes](api-map.json) · [Installed runs and exceptions](receipts.json)
· [Staged download sources](https://github.com/haoming-luo/agentfem.com/tree/02693e9bacef6dfed75f9b774c250c63b8442832/benchmarks/assets)

## What was examined

128 entry scripts: the original 78, 40 later projects (including a separate
CEA history and two diagnostics), and 10 platform examples. This is not
128 independently reproduced decks. The map uses the revised versions of
all 75 downloadable projects. It lists direct call spellings, not receiver
types, dynamic calls or a promise of solver coverage. All 230 resolve to
callables in at least one installed wheel. There are 206 shared spellings,
five core-only and 19 later-only. The 99 single-use spellings and 38
pairs of repeated blocks are review leads, not automatic rejection criteria.

The two isolated branches share a much older ancestor. Do not overwrite
one with the other. Both wheels identify as 0.6.3.dev0. Use their hashes,
not the version string. No joint wheel, new Cast3M run, Windows/Linux
qualification or public release is implied.

## Decisions

| Area | Decision and evidence |
| --- | --- |
| Annular fluid / shell modes | Keep the old convenience function for callers. In the model, expose Fourier order, compliant walls, end restraints, grounding and links. Reuse pressure operators, shell segments, static condensation and modal algebra. A single compliant wall, an order-two mode and pressure work test alternatives to the original two-wall arrangement. This is a reduced axisymmetric-harmonic model, not general 3D FSI. |
| Joint and resultant loads | One public nodal readback replaces manual vector assembly and destruction in three projects. Keep support ownership, zero load, interface normal and signs covered by tests. |
| Modal and reduced systems | Share scale-aware symmetry and residual checks. Keep interval search, mass orthogonality and cluster contracts. Use reciprocal eigenvalues only for a positive pencil with an inaccurate direct solve; verify against the original equations. |
| Fiber sections | A custom trial law could mutate committed history during unsuccessful axial-force searches. Copy mutable histories at the law boundary, not the entire model. Keep the J2 path. Reject nonfinite and nonscalar loading. |
| Local calculations | Keep independent scalar reference roots (preston1, zeril1), basis transformation (ohno2), principal stresses (3D contact) and the explicit restart decision (plas12). Keep the compatibility equation in plas14 visible pending a second use; do not generalize its root selection. Keep dy_devo8's alternative sign convention explicit. |
| Forms, elements, fracture | Do not replace different constitutive assumptions, stabilization, field recovery or crack integrals with aliases because two scripts look alike. Keep UFL and direct field sampling visible where needed. Preserve diagnostic vs original formulations. |
| Before integration | Reconcile the two heat-reaction contracts (constraint vs geometric boundary, including shared corners). Preserve the later rigid-mode projection in modal search together with the stricter residual checks. Run both suites on a single installed artifact before claiming common coverage. |

## Reproduction

Use the [static audit instructions](../../README.md#review-a-project-and-its-distributed-copy).
The site build is reproducible with `node tools/benchmarks.mjs --check`.
The map pins each script to the ZIP that carries it. Figures and original
measurements keep their own commits. All 119 cards were checked, including
44 media-only cards. For the 68 original and seven later downloads,
audit the actual source against the wheel identified on the card.
Unpack into a fresh directory; run `agentfem check` then
`agentfem run --local-runtime --run-id package --require-verified` there.

- Core 9a21a92d: 209 selected tests, 58 knowledge cards and strict docs.
  The 78 original projects completed 80 installed runs; 254 claims and
  234 independently recalculated deck checks passed. Retain the original
  inequalities, units and formulas. All 288 histories and all 204 integration
  point datasets matched. The [six prior archive differences](../../diagnostics/README.md)
  above 1% still exist. The archive comparison is not the deck criterion.
- Later 1058e748: 36 section tests. For 40 source projects, 99 runs and
  395 observations reproduced the previous values and verdicts, including
  intentional failures. 58 runs accepted, 41 rejected. The ordinary dyna8
  run still misses modes 2–6. Do not promote it or testICT3. The seven
  edited later downloads separately reproduced 34 checks, 45 histories
  and 25 heavy field references.
- An independent reader predicted the support-mirror and spring changes.
  The unpacked fsi4 passed both 5% checks. Moving all springs to the
  opposite end preserved the frequencies. Doubling stiffness completed
  the solve but failed both checks (exit 3). Never use success of a
  numerical solve as the acceptance criterion.

## Historical migration: strict comparison failed on two cases

The old 1e-9 change limit remains in force. The record reports failed
comparisons explicitly, including repeated gate/archive observations.
There is no waiver or replacement of the original run.

* dyna7: the old two interval roots had residuals above 1e-7. Evaluating
  the Rayleigh quotient on the same mass-normalized vectors brought both
  below 1.3e-11. Inverse iteration, Lanczos, Arnoldi and the independent
  archived frequencies corroborate the change. The largest absolute
  difference from the Cast3M 2026 archive is below 1.3e-11 Hz.
* vibr6: compare the first five at-rest transverse shapes independently
  against sin(j π (x + L/2) / L), L = 2 m, using the saved node positions.
  Divide by the peak nodal magnitude and align one sign per mode. The
  largest absolute discrepancy fell from 2.19e-9 to 3.22e-11. The first
  and third modes reverse sign; even after sign alignment two modes exceed
  the old migration threshold. The speed bracket stays [24, 25] m/s.
  No sign or scaling correction is applied to the stored fields.

Keep these two historical comparisons visible for independent review
before replacing a baseline. The branch is for review, not deployment.
