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

## Recheck a source

Start with the [original reviews](../2026-12-29-writing/README.md).
Apply [editability](revisions.tsv), [independent checks](cross-check.tsv)
and [point sampling](sampling.tsv) in order. A revision names the prior
source, its prior score, the reviewed edit and its remaining limitation.
The controls are independent review copies; their original private projects
are not distributed with AgentFEM.

```sh
d=validation/cast3m/evidence
r=$d/2026-12-29-editability
python -m validation.cast3m.review_cards "$d/2026-12-29-writing/reviews.tsv" \
  --revision "$r/revisions.tsv" --revision "$r/cross-check.tsv" \
  --revision "$r/sampling.tsv" gallery "$SITE/benchmarks/assets"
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
