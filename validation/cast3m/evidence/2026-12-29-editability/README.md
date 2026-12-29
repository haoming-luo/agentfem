# Editing a model and checking the change

These receipts cover the 36 remaining editability reviews: 17 downloads,
four platform projects and 15 locally reviewed controls. A score describes
the source. A run describes one input, not the validity of every model that
can be made by editing it. No change to a Cast3M reference or tolerance is
part of this review.

## Installed comparison

macOS arm64, AgentFEM `2cee781968042cb423a783699cd24118be466ceb`,
wheel SHA-256 `efb42239240cc458e97046d9c926a3c039440f44652d65b6fab3886dc31a1b64`,
gallery `haoming-luo/agentfem.com@be84df96b683534a09b72f455061f0c5fb21a0e9`.
Use these pins for the receipts below; later source reviews do not rewrite
their input hashes.

* [All 75 downloads](gallery.tsv) ran with 241 passing claims. Compared
  with `770b8c45`, the 1,012 quantities, 317 histories, 366 fields,
  2,916 arrays across 73 XDMF results and 628 supplemental assets
  showed no changes. This is not a pass count for the full 136-source
  inventory. In particular, keep the independent dyna8 and limitT3 gaps.
* [Per-input runs](runs.tsv), series `main`: 36 baselines, 52 valid edits
  and 46 wrong controls that solved but failed a named check (933 checks
  in all). A negative control is successful only when the intended claim
  rejects it. Check the specific run ID, not the most recent output.
* The 17 extra probes in that table are separate: five valid edits, two
  rejected by claims, eight rejected inputs and two demonstrations of the
  **old** false acceptance in test_pres_cham. They do not raise the baseline
  count. Neither do repeat runs on other builds.

## Independent follow-up

New evidence is additive; the original inputs and failed controls remain
above. macOS arm64, installed wheel built at `27044715639b4170f5cbd909686d80256d305ffd`
(SHA-256 `72d0744676ab217b7270ad3f5f0e79e4509ea068296e3ede625c7a7c27cf3265`),
gallery `haoming-luo/agentfem.com@435206a0310960db65083a7c4376de339b85ab9d`.
The platform heat example is identified by its separate source hash in
[the review delta](transfer.tsv), not installed as part of that wheel.

* [75 downloads](gallery-followup.tsv), 261 passing claims.
  Of the **old** numerical channels, 71 projects were unchanged. Four
  stationary contact models changed. Preserve the [failed comparison with
  the earlier formulation](contact-oracle.json): 12 channels above the
  unchanged 1e-9 gate (iteration diagnostics excluded). These are five
  distinct 2D force/moment quantities and repeated reports thereof.
  In all five the absolute error against the independent solution fell;
  the largest fell from 5.96e-9 to 2.07e-12. Not every 3D component
  improved. The five contact projects match the intermediate fixed-plane
  build `ade330b0` including 25 HDF5 arrays. The change uses nodal offsets
  from the plane *before* interpolation on first-order fixed geometry;
  it does not set a small penetration to zero.
* [151 input pairs](runs-followup.tsv): 36 baselines and 52 edits passed;
  the same 46 invalid controls were caught. 965 checks in the main
  series. The other 17 probes have the same breakdown as before.
  All 958 common checks kept their expectations, thresholds and decisions;
  32 new assertions passed. [Six contact pairs](contact-controls.json)
  use pressure = positive overtravel / (height / modulus + 1 / penalty).
  The largest relative reaction error fell from 9.06e-8 to 2.07e-10.
  The half-overtravel controls satisfy that mechanical law but still
  fail the deck checks. See also [54 contact trials](contact-edits.json).
* [Additional changes and counterexamples](transfer-runs.tsv): 12 accepted,
  12 rejected. A shifted flux can preserve total heat. A flipped load can
  preserve the magnitude of an intensity factor. Check a first moment and
  the signed displacement too. A support swap can give the same buckling
  factor; inspect the clamped end of the mode. Do not count repeated
  inputs as new projects.
* [Initial acceleration](initial-motion.json) is checked against the
  semidiscrete mass balance, including nonzero load at the origin and
  free release. [A second interpreter](initial-motion-portable.json)
  exercised installed operators with PETSc and JIT unavailable on this
  Mac. It is not a Windows hardware run.
* [Cell sampling](cell-sampling.json): one coordinate pass for several
  fields. At 2,744 sites in Contact3Djeu, median time for the sampling
  component was 1.813 vs 1.485 ms. The explicit-site API does not save a
  coordinate pass; no speed claim for that path or the whole simulation.
  MPI checks expression layout, not the identity of physically different
  fields that happen to share a function space and expression structure.

## Recheck a source

Start with the [original reviews](../2026-12-29-writing/README.md).
Apply [editability](revisions.tsv), [independent checks](cross-check.tsv),
[point sampling](sampling.tsv) and [model transfer](transfer.tsv) in order.
A revision names the prior
source, its prior score, the reviewed edit and its remaining limitation.
The controls are independent review copies; their original private projects
are not distributed with AgentFEM.

```sh
d=validation/cast3m/evidence
r=$d/2026-12-29-editability
python -m validation.cast3m.review_cards "$d/2026-12-29-writing/reviews.tsv" \
  --revision "$r/revisions.tsv" --revision "$r/cross-check.tsv" \
  --revision "$r/sampling.tsv" --revision "$r/transfer.tsv" \
  gallery "$SITE/benchmarks/assets"
```

Use `platform validation/cast3m` or `control "$HANDOFF/reviewed"`
instead of the final source group and path to check the other two groups.

## What changed in the engine

* [Dynamic run](transient.json): alternating installed commands on the
  same dy_devo8 input with warm caches and one thread. Median elapsed time
  fell from 99.97 to 1.64 seconds. All 120,077 trace values and five
  attachments matched. This comparison uses the **two wheels in the
  receipt**; it is neither a cold-start estimate nor a general speedup.
* [History cost](history.tsv): replay of interpolated accepted records,
  not a new FE solve. At 400 increments, validation visits fell from
  160,801 to 801. Work and checkpoint digests matched for both paths.
* [Affine constraints](mpi-affine-cost.json): matched two- and four-rank
  paths, with work counts distinguished from wall time. [Boundary selection](mesh-translation.json)
  covers facet and extreme-vertex membership and assembled loads on
  one, two and four ranks, not displacement solutions. The selection
  tolerance follows the tested axis; explicitly requested physical
  tolerances still take precedence.
