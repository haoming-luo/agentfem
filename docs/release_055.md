# 0.5.5 · Development checks

**Feature freeze · 19 December 2026 · not a release.** The goal is to change
the physics in a readable case and check the result without writing another
solver. Use the [roadmap](product_roadmap.md) for ownership. The checks below
refer to a combined development build, not the last published package.

## What to try

| Question | Starting point | What to check |
| --- | --- | --- |
| Did the load reach the intended face? | [Saved review and probes](https://github.com/haoming-luo/agentfem/blob/0e701aa80dfa72d8690e7f8dfd5c6397daaa349b/docs/workflow_usability.md#check-a-saved-model-and-follow-a-result) | An empty selection returns `AFM-REVIEW-EMPTY-LOAD`. Check the region and units before solving. |
| Did the temperature field reach mechanics? | [Heat and cylinder references](https://github.com/haoming-luo/agentfem/tree/0e701aa80dfa72d8690e7f8dfd5c6397daaa349b/validation/thermal_accuracy) | Compare the temperature profile and unsmoothed stresses. For regional histories match material, region and integration point across restart. |
| Which side of a shell is in tension? | [Elastic edge bending](reference/elastic_shell_foundation.md) | Compare the top, middle and bottom stresses, rotations, curvature and work. |
| Does a finer mesh resolve bending? | [Solid bending](reference/solid_bending.md) | Compare the same load and measurement. An experimental Hex8 locking check is not a default formulation. |
| Did the metal spring back? | [Plastic strip and restart](reference/plastic_shell_development.md#installed-four-node-restart) | Distinguish the profile under load from the one after tool removal. The saved path coordinate is not seconds. |
| Did contact persist after withdrawal? | [Spatial tools and checks](https://github.com/haoming-luo/agentfem/tree/0367655c017fcd4bcc6b5d5a34f57c8e4d8ccda6/validation/spatial_shell) | Inspect force, moment, work and the loss of contact, not only the last image. |
| Did a larger explicit step change damage? | [Saved cell and contact histories](accepted_process_output.md#compare-damage-and-contact-without-reading-every-field) | Match loading direction and tool travel. Check onset brackets and affected volume against a control. No universal mass factor is recommended. |

## What was checked together

The three inputs were Track B `da700028`, spatial contact `0367655c` and
materials and verification `0e701aa8`. Tests imported a native development
wheel outside the source tree on macOS arm64, CPython 3.11, DOLFINx 0.11.

- The targeted serial suite passed 422 tests. Both rank-only checks passed
  in runs with two and four ranks (24 tests each). The serial-only material
  identity test ran separately. The suites overlap.
- A second selection passed 256 tests for mesh, solids, thermal transfer
  and dynamics. All eight two-rank contact checks passed separately.
- The installed CLI rejected a saved review with an empty loaded edge, then
  accepted the corrected selection without executing the case. A snapshot
  cannot establish that a later case edit is correct.
- The thermal suite reproduced all 22 transient, 68 convection and three
  cylinder records. The finest cubic cylinder had 0.00939% relative radial
  stress error in the volume L2 norm. This is an accuracy check, not a timing.
- The elastic plate stored 3 N mm to within 3e-10 N mm of the analytical
  value. The off-axis press replay matched all 42 remaining frames including
  layer histories and tool records. ParaView read 84 frames and 3,780 contact
  samples. Distributed checks cover selected shell and material paths, not
  every combination of contact, material and restart.
- The 0.5 mm four-node strip completed 560 forming increments and unloading.
  Its signed flange angle was −16.551534°. All 141 frames matched the archived
  run at identical path coordinates: mesh, displacement, rotation and five
  layers of equivalent plastic strain. Both released edges (702 points)
  matched the archived CSV byte for byte. The default triangle project
  separately reproduced the previous 16.585345° magnitude; the two meshes
  are not expected to give identical angles.

## The square cup is an experiment

The [NUMISHEET ’93 square cup](https://github.com/haoming-luo/agentfem/blob/0367655c017fcd4bcc6b5d5a34f57c8e4d8ccda6/evidence/contact/square-cup-055.md)
is measured **under load at 40 mm**. It is separate from the 70 mm strip
springback test. Restart at 15 mm reproduced all 142 remaining frames and
tool records exactly. Only one measured direction passed:

| Draw-in | Computed (mm) | Published interval (mm) | Decision |
| --- | ---: | ---: | --- |
| Dx | 29.412 | 26.75–29.60 | Inside |
| Dy | 30.054 | 26.75–29.58 | 0.474 above |
| Dd | 17.816 | 14.60–16.31 | 1.506 above |

The experimental check (`square_cup.py RUN --require-experiment`) correctly
returns nonzero. Keep this result visible. Do not use restart agreement as an
experimental pass or fit the material to the three measurements.

## Before publication

Include all three lines: the spatial branch alone does not contain the last
Track B history and inertia changes. Review the exact integrated revision,
run its CI and test the actual distribution files in a clean environment.
Check the installed command, native path, restart, field readback and agent
guidance against those files. Keep the experiment separate from supported
features. This development wheel is not a distribution candidate.
