# Heated constant-load creep

Run `agentfem run --name baseline` in this folder. No AI or custom solver is
needed. The project first solves steady conduction, transfers its temperature
through the ordinary stage interface, and runs a two-second creep hold.

Both end temperatures are 450 K; side walls are insulated. The interior
temperature therefore has the exact solution 450 K. The 1 mm cube is held
at 100 MPa axial stress with free lateral contraction. E = 200000 MPa,
nu = 0.3, and thermal expansion is deliberately zero to isolate the
temperature-dependent creep rate.

The synthetic Norton law has A = 1e-4/s at 400 K, reference stress 100 MPa,
n = 3 and activation energy Q = 40000 J/mol. Its exact axial creep strain is

`2 * 1e-4 * exp((40000 / 8.31446261815324) * (1/400 - 1/450))`

or approximately 0.000761033. The project checks temperature, stress and
creep strain before publishing standard fields and histories. Tests also
cover 400 K, 4/8 increments and checkpoint continuation.
The final fields are exported to `results.xdmf` for the viewer or ParaView;
the scalar histories remain in `result.json`.

This is a one-way **steady** heat-to-creep reference, not a transient heating
history, a two-way heat-generation model or a calibrated alloy. A stage starts
without model loads by default; `inherit_model_loads=True` explicitly keeps
the hold traction active.
