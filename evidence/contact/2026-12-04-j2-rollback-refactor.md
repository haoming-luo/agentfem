# 0.5.2 J2 recovery regression

Scope: Step selection and rollback bookkeeping; no change to contact forces,
material integration, checkpoint file format or published field names.

- Before the rollback refactor: 33 standard J2 tests passed.
- After: 189 passed across `test_finite_strain_j2_standard.py`,
  `test_finite_j2_facet_contact.py` and `test_finite_j2_normal_augmentation.py`.
  The new failure test pauses at half load, interrupts resume after mutating
  displacement and history, then retries and compares with a continuous run.
- `tests/finite_j2_fixed_plane_mpi_driver.py` passed on 1, 2 and 4 ranks.
  The four-rank partition had contact point counts [12, 0, 12, 0].
  All three passed failure injection, checkpoint restart and XDMF/HDF readback.
- Installed smoke: built a local macOS arm64 CPython 3.11 wheel, installed in
  a temporary directory using the existing FEniCSx dependencies, checked
  the import location, and ran the same driver on two ranks. Maximum
  displacement difference against the serial comparison: 6.45e-16 or less.
  This was an isolated package smoke, not a fresh dependency install or a release.
