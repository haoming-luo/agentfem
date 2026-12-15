# {{PROJECT_NAME}}

Run `agentfem run` for a 3D linear-elastic cantilever in SI units.
The model writes displacement and stress fields. Open the recommended
file and apply Warp once to the reference geometry.

In the run's `result.json`, `tip_U2` is the vertical displacement at
(1, 0.1, 0.1) m. It should be negative. The vector `fixed_reaction` is the
support force on the body: its y-component should be +40,000 N to balance
the downward traction of 1 MPa on the 0.2 m × 0.2 m end face.

To review the model without solving, use `python case.py --review`.
It builds the model and may compile boundary integrals, but publishes no
run. `agentfem check` only checks the project without executing `case.py`.
This small example does not establish mesh convergence.
