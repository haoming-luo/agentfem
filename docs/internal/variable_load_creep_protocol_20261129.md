# Variable-load primary creep: bounded reference

Frozen before running the new checks, 2026-11-29.

Source: [COMSOL 6.3 Primary Creep Under Nonconstant Load](https://doc.comsol.com/6.3/doc/com.comsol.help.models.nsm.variable_load_creep/variable_load_creep.html),
which cites Becker, NAFEMS R0080 (2001). This uses the publicly documented
time-hardening branch, not a claim of running COMSOL or the full NAFEMS suite.

The published accumulated uniaxial law is
`epsilon_c = 3.125e-14 * sigma_MPa**5 * sqrt(t_hours)`.
Stress changes from 200 to 250 MPa at 100 h; end time is 200 h.
The AgentFEM rate exponent is therefore **-0.5**, not the source's
accumulated-strain exponent +0.5. Its rate coefficient is half the
accumulated-law coefficient when reference stress/time are 1 MPa/1 h.

Reference evaluation independently integrates each constant-stress segment:
`B*sigma**5*(sqrt(t_end)-sqrt(t_start))`. Physical time is not reset at
the load change. Equal biaxial stress has the same Mises stress as the
uniaxial case and half its xx creep strain; zz ensures zero trace.
The source's printed second-branch coefficients are rounded; the check uses
the unrounded material constants and separately checks agreement with the
printed values at their displayed precision.

Acceptance: full tensor relative error <= 1e-12 (absolute <= 1e-14);
one segment versus 100 subdivisions agrees at this tolerance. Hour and
second representations agree, with both reference time and rate coefficient
converted. An intentionally reset clock must differ materially, proving the
test can detect history loss. Start-time singular rate is integrated without
an arbitrary time offset.

This is a constitutive integration reference. The published large accumulated
strain is not used to certify a small-strain structural geometry. Structural
constant-load, relaxation, spatial thermal and checkpoint tests are separate.
Strain hardening is not substituted by time hardening and remains out of this
acceptance scope.
