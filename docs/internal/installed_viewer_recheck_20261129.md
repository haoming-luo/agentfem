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
