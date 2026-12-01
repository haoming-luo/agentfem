# Fixed-strain Norton relaxation

Run `agentfem run --name baseline` in this folder. The model uses N/mm/MPa/s,
E=200000 MPa, nu=0.3, A=1e-4/s, reference stress100 MPa and exponent3.
An imposed axial strain0.001 initializes stress200 MPa; the following2 seconds
relax at fixed strain with free lateral contraction, using64 increments.
The exact elastic preload is assigned before the creep interval, so its
initial stored energy is included in the mechanical ledger.

The result includes numerical and continuous analytical stress histories in
MPa versus seconds. Maximum trajectory error divided by initial stress must
remain below1%. The independent reference is
sigma(t)=[sigma0^-2+2*(E*A/reference^3)*t]^-0.5.
The existing test also checks16/32/64-step convergence. This project defines
the fixture, not a material-specific experimental calibration.

Model units are declared and propagated to displacement/stress fields;
creep strain is dimensionless. The two comparison histories explicitly carry
MPa and seconds. Nodal reaction uses N; energy histories and the generalized
reaction conjugate to dimensionless amplitude use N mm.
The final accepted fields are available as `results.xdmf` in the run directory.
