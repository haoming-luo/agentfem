# Installed visualization recheck

The normal fenicsx-env installation, not a source-checkout import, was used
outside the checkout. No simulation rerun or result-file modification.

| Existing result | First and last frame read | Layout retained |
| --- | --- | --- |
| Hybrid aerogel, monotonic 1x4 | Pass | 4 cells, 10 points; nodal displacement has 3 components; stress and Piola tensors have 9; history has 24 |
| Composite pressing, run 003 | Pass | 255041 cells, 296074 points; displacement has 3 components, Cauchy stress 9, four scalar damage fields |

Descriptor hashes were unchanged after reading. This does not claim a new
full HDF-file integrity audit. The installed reader/export regression also
passed 96 tests, including real rendering, with scalar/vector/tensor and
arbitrary history widths (1, 2, 3, 4, 6, 9, 12, 24).

The correction lives in shared output-array normalization and legacy reading,
not either project's case. It preserves tensor structure and pads only actual
2D vectors for visualization; a one-component history is not promoted to a
vector. The successful checks establish these formats and fixtures, not all
third-party XDMF variants. No viewer service was left running by this audit.

## Complete saved-sequence follow-up

The same ordinary installation was subsequently used to read every available
frame with the public `inspect_visualization` / `read_visualization_frame`
entry points. The selected aerogel artifact contains one saved frame, not an
animation sequence. All 25 composite frames passed. Each frame had finite
geometry and numeric field arrays, valid node/cell tuple counts, and the same
field layout as that result's first frame (five aerogel fields; seven composite
fields). Descriptor hashes again remained unchanged.

The compact per-frame shapes/ranges are retained in the private workspace as
`outputs/viewer-all-frames-20261130.json`; user paths and simulation arrays are
not copied into this public report. This is read/format verification, not a
new numerical validation of either material model. No solver or viewer server
was started.
