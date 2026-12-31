# Editable engineering models · review 1

[Writing guide](../../../../docs/guide/case_writing.md) · [Before and after](reviews.tsv) · [Previous inventory](../2026-12-29-joint/README.md)

**Unit of review:** one selected `case.py` per project. The 128 previous
projects plus eight beam, shell, section and plasticity projects from the
fourteenth batch give 136. A deck, a download, an analyst's historical
copy and an installed run do not represent four new physical problems.

The ledger uses **A G M B S O V E** in the order in the guide. Scores were
recorded before editing. Each row identifies two revisions and excerpts,
one strength, an initial gap, a further check, the action and a remaining
limitation. A hold concerns the script, not the answer. For example,
`mixed_heat` hid the source selection in the geometry builder (H).
It now selects nodes of seven upper cells explicitly. The separate source
controls still distinguish 890 W from 800 W.

| Reviewed scripts | Before /32 | After /32 | Executable edits | Explanations only | Kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| 75 gallery | 30.40 | 31.76 | 56 | 18 | 1 |
| 10 platform | 28.70 | 31.60 | 10 | 0 | 0 |
| 51 separate copies | 30.16 | 31.61 | 40 | 11 | 0 |

Changes in whitespace, comments and docstrings alone are not executable
edits. 96 of 136 scripts now cover the full checklist. This ceiling makes
the card useful for finding omissions, not ranking solvers. Editability
still has gaps in 36 scripts (previously 108). Inspect the recorded limitations
before choosing an example.

## Recheck the evidence

From the software checkout, set `cards` to the ledger and pass the matching
website checkout or the independent copy directory, not a folder of old outputs.

```sh
cards=validation/cast3m/evidence/2026-12-29-writing/reviews.tsv
python -m validation.cast3m.review_cards "$cards" platform validation/cast3m
python -m validation.cast3m.review_cards "$cards" gallery "$SITE/benchmarks/assets"
python -m validation.cast3m.review_cards "$cards" control "$HANDOFF/reviewed"
```

Use `--stage before` on the original checkout. Checks are read-only: exact
membership, digest, excerpt, completeness and formatting. They do not infer
a physical decision from the presence of a keyword. The 51 control sources
belong to other campaigns. Review copies are kept separate, not substituted
into their original archives or distributed as new gallery projects.

## Installed runs

macOS arm64, CPython 3.11, AgentFEM 0.6.3.dev0. The same installed runtime
as the [prior campaign](../2026-12-29-joint/README.md) is used for the
gallery, platform and applicable follow-up tests. Wheel SHA-256:
`2db47561bd5771bfd8fe3f5da6ea0621b4493f9b4f20c6beaab8b45f05593098`.

- **Downloads:** site 81a0bdb0 → fe16e0f0. All 75 ZIP projects passed again,
  including 234 checked claims. No reported differences across 1,004 quantities,
  317 histories, 366 fields, 73 XDMF records, 2,916 arrays, 628 supplements
  and the claim definitions and measurements. See [the replay commands](../../README.md#replay-the-downloads-with-one-installed-wheel).
- **Platform:** software source 867db1ed → this review. 65 controls:
  41 accepted, 24 rejected as specified. All 29 steady/mixed/rod and
  convection runs preserved their claims, histories and 471 data arrays
  or tables. The 18 patch/shock runs preserved 56,664 field and 29,760
  history values. Maximum absolute difference in their summary quantities:
  5.78e-15 or less. Of 18 material runs, three shear comparisons using a
  spatial boundary profile changed by at most 4.45e-16 m in displacement
  and 1.87e-9 Pa in stress. No iteration or decision changed.
- **Fourteenth batch:** 16 pairs across eight projects, nominal and half
  loading. Separate installation at 2fcbf248, wheel SHA-256
  `4f42bdcf503c71e3d07394cb1198d134469b57e61d0221287ba98a0c627e7722`.
  Equal observations and decisions. Moving the two bracketing stations
  in `elas19` is now rejected. LE8 remains a conditional alternative-formulation
  comparison on the specified mesh, not a general convergence result.

- **Other control copies:** 11 material projects (20 pairs, 64 claims),
  10 dynamics projects (22 pairs, including two failures before publication;
  178 claims on published pairs), 15 solid and fracture projects (31 pairs,
  89 claims). Original controls retain their verdicts. The last group compares
  2,585,738 floating-point values; maximum scaled artifact difference 1.31e-13.
  Seven other scripts have comment changes only, checked against the original
  syntax trees. These counts are not additional gallery downloads.

## Checks that can distinguish two converged runs

- A stationary specimen can reproduce the uniaxial stress law at zero strain.
  In `plas9`, replacing the actual displacement with zero now fails the
  station-wise kinematic check. Reversing the signed axial force in `plas12`
  fails at 100 °C even though an area based on absolute values cannot tell.
  Reducing the shear load in `norton_cis1` from 70 to 7 MPa leaves no active
  sample: reject instead of accepting an empty error set.
- `thme1` rejects 3 s increments missing the 10 s station. Subdivision into
  three works. In `cube` and `plas4`, a different path can pass local stress
  integration yet miss the original references by 27.8% and 21.7%. The
  historical targets remain fixed. `zeril1` rejects sampling schedules
  where the relative plastic error is undefined.
- Doubling the frame stride in `dy_devo4` used to reduce implicit samples
  from 251 to 126. The edited model keeps 251 and all four histories.
  [DYNA8](../../diagnostics/dyna8/README.md) still fails five of six original
  strict 1% checks. The stress discrepancy in `limitT3` is retained too.

This is an AgentFEM regression and writing review. We did not rerun Cast3M,
requalify another operating system or change the original numerical limits.
