# 0.5.1 arbitrary-component output repair

## Root cause and scope

A project using the standard `solve_result(output=...)` route exported a
24-component cell history as XDMF `Matrix` with dimensions `4 24`. VTK interpreted
it as one tuple with 96 components, not four tuples with 24 components. Surface
extraction returned no cells. The finite-element result itself remained intact.

The writer now distinguishes tuple dimensions from matrix dimensions. Generic
state vectors use `N 1 C`; genuine 3×3 tensors retain tensor metadata. The
composite-tetrahedron writer shares this rule and checks field shape between
ranks and frames. Legacy direct-HDF matrices are normalized through a temporary
read index. Source files and numerical values remain unchanged.

## Acceptance

- Source-checkout run: 213 tests passed (13.49 s), with real rendering enabled.
  Suites: `test_xdmf_state_arrays`, `test_result_inspection`, `test_live_xdmf`,
  `test_xdmf_layout`, `test_integration_point_output`, `test_composite_tet_workflow`,
  `test_viewer_export`, `test_result_viewer`, `test_viewer_smoothing`,
  `test_xdmf_cell_ordering`, `test_history_output_cadence`.
- New output: independent VTK reading; node/cell association; widths
  1/2/3/4/6/9/12/24; two frames; exact HDF values; surface and warp checks.
- Legacy output: widths 4/6/9/12/24; first/last frames; exact HDF values;
  unchanged file hashes; inconsistent dimensions rejected.
- Actual aerogel result: four cells, ten points; displacement, magnitude,
  two nine-component tensors and a 24-component history read exactly. Viewer
  export produced a PNG; all original XML/HDF SHA-256 hashes were unchanged.
  This result contains one frame, so it does not validate process animation.
- Installed candidate: 50 tests passed (2.59 s) outside the checkout, with
  pytest's source-path injection disabled and real rendering enabled. The
  installed reader/exporter repeated the aerogel exact-value/hash checks and
  produced the same field shapes. The local viewer server started successfully.
  Interactive browser operation is not claimed by the headless rendering test.

Private project data and paths are not included in the repository. Local evidence
is retained under `outputs/aerogel-xdmf-acceptance-20261129` in the development
workspace; JUnit: `/tmp/xdmf-final.xml`. This is a software-format acceptance,
not validation of the aerogel material model. No release or PR is created.
