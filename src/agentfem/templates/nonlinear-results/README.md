# {{PROJECT_NAME}}

Run `agentfem run` in serial for a displacement-controlled hyperelastic
solid in SI units. Plot `loaded_end_reaction` (global +x, N) against the
mean displacement of the loaded face (m), not a point displacement.
Use only retained accepted samples; do not fill missing stations.
This example has no natural loads, contact or multipoint constraints.

To review the model without solving, use `python case.py --review`.
It builds the model and may compile boundary integrals, but publishes no
run. `agentfem check` only checks the project without executing `case.py`.
This small example does not establish mesh convergence.
