# Pressure on a thick elliptical plate

Run `agentfem check`, then `agentfem run`. Open the run's `results.xdmf`
for displacement and cell stress. In `case.py` you can change the pressure,
steel, supports and mesh. The model does not import a benchmark solver.

At the default 1 MPa top pressure, compare the reported `surface_S22_D` with
the NAFEMS LE10 reference −5.38 MPa. This is a *surface* measurement on the
inner edge, not the stress in the nearest cell. The reference reports a nodal
recovery; the project uses continuous linear L2 recovery and keeps the original
cell stress. The frozen verification runner and its reference limits remain
separate from this editable project.
