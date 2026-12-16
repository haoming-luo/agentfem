# {{PROJECT_NAME}}

Run `agentfem run` for a linear Newmark beam in SI units. Compare the
`tip_U2` history in metres with the saved displacement fields. The initial
state plus six increments give seven history samples, but only three
field frames. Changing the frame interval does not change the time step.

To review the model without solving, use `python case.py --review`.
It builds the model and may compile boundary integrals, but publishes no
run. `agentfem check` only checks the project without executing `case.py`.
This small example does not establish mesh convergence.
