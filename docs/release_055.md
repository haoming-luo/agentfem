# AgentFEM 0.5.5 · From a material test to a formed sheet

How far does a sheet flow into a die? How much does a flange spring back
after unloading? AgentFEM 0.5.5 records the motion of the tools, the force
they carry and the plastic history through the sheet. Two NUMISHEET ’93
projects separate forming under load from the shape after release.

![Forming and springback of the strip](assets/images/release055/AgentFEM-02-NUMISHEET93-springback.png)

## What changed

- Use a four-node shell or the existing triangular shell on the same 70 mm
  draw-bend project. Inspect the five layer histories before and after release.
  For an initially flat sheet, the [Barlat–Lian model](reference/plastic_shell_development.md#barlatlian-sheet-plasticity)
  takes tensile r-values, a rolling direction and tabulated hardening.
- Bring both sheet faces into contact with translating rigid surfaces.
  Control the travel of the punch while solving for one holder position
  at a prescribed force. Tool rotation and multiple independent force
  axes remain outside this experimental path.
- Assign supported history materials by region, transfer temperatures
  to mechanics and preserve the material identity through restart.
  Check a saved model for an empty load region before dispatching a solve.
- In explicit dynamics, inspect added inertia and compare damage at the
  same tool travel. A larger stable increment does not establish that
  mass scaling preserved the physical response.

## What to try

| Question | Starting point | What to check |
| --- | --- | --- |
| Did the load reach the intended face? | [Saved review and probes](https://github.com/haoming-luo/agentfem/blob/0e701aa80dfa72d8690e7f8dfd5c6397daaa349b/docs/workflow_usability.md#check-a-saved-model-and-follow-a-result) | An empty selection returns `AFM-REVIEW-EMPTY-LOAD`. Check the region and units before solving. |
| Did the temperature field reach mechanics? | [Heat and cylinder references](https://github.com/haoming-luo/agentfem/tree/0e701aa80dfa72d8690e7f8dfd5c6397daaa349b/validation/thermal_accuracy) | Compare the temperature profile and unsmoothed stresses. For regional histories match material, region and integration point across restart. |
| Which side of a shell is in tension? | [Elastic edge bending](reference/elastic_shell_foundation.md) | Compare the top, middle and bottom stresses, rotations, curvature and work. |
| Does a finer mesh resolve bending? | [Solid bending](reference/solid_bending.md) | Compare the same load and measurement. An experimental Hex8 locking check is not a default formulation. |
| Did the metal spring back? | [Plastic strip and restart](reference/plastic_shell_development.md#installed-four-node-restart) | Distinguish the profile under load from the one after tool removal. The saved path coordinate is not seconds. |
| Did contact persist after withdrawal? | [Spatial tools and checks](https://github.com/haoming-luo/agentfem/tree/5e08d838fd3277520cbd38d16816e67c98eff410/validation/spatial_shell) | Inspect force, moment, work and the loss of contact, not only the last image. |
| Did a larger explicit step change damage? | [Saved cell and contact histories](accepted_process_output.md#compare-damage-and-contact-without-reading-every-field) | Match loading direction and tool travel. Check onset brackets and affected volume against a control. No universal mass factor is recommended. |

## Joint development checks before the final integration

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

## Square cup drawing

The [40 mm square cup](https://github.com/haoming-luo/agentfem/tree/5e08d838fd3277520cbd38d16816e67c98eff410/examples/numisheet93_square_cup)
ends **under load**. The first joint build used fixed contact offsets
and passed one of three experimental intervals. Tracking the changing
sheet thickness on both faces brought the two edge readings into range.
The diagonal remained high with the measured directional r-values.

![Directional and normal anisotropy on three quarter meshes](assets/images/release055/AgentFEM-11-Cup-Stations.png)

| 40 mm stroke, 70 × 70 quadrant | Rolling (mm) | Transverse (mm) | Diagonal (mm) |
| --- | ---: | ---: | ---: |
| [Experimental range](https://www.mdpi.com/2075-4701/12/1/52) | 26.75–29.60 | 26.75–29.58 | 14.60–16.31 |
| Directional r-values | 28.447 | 28.106 | 16.657 |
| Normal anisotropy, mean r = 1.77 | 29.094 | 29.094 | 16.097 |

The normal-anisotropy model met all three intervals on the 42 × 42 and
70 × 70 grids and missed all three on the 28 × 28 grid. Symmetry forces
the two edge values to agree in this idealization. Neither model resolved
the measured local thinning near the shoulder. The [paired study](https://github.com/haoming-luo/agentfem/blob/5e08d838fd3277520cbd38d16816e67c98eff410/evidence/contact/cup-stations-055.md)
retains all six results, experimental sources, input digests and limitations.
Use the original three directional measurements when directional behavior
matters. No material law was fitted to the cup measurements.

## Release scope

The [release contract](https://github.com/haoming-luo/agentfem/blob/v0.5.5/src/agentfem/release/0.5.5.json)
lists workflow maturity and exclusions. Shell forming, spatial contact,
regional history and mass-scaling paths are experimental. Preserve
the case, the installed version, run records and companion HDF5 files
when reproducing a result.
