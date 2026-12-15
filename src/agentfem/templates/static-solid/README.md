# {{PROJECT_NAME}}

Run `agentfem run` for a 2D plane-strain cantilever in SI units.
The left edge is clamped and the right edge carries a downward traction
of 1 MPa. The summary reports `displacement_max_abs` in metres: the largest
absolute displacement component, not the displacement at a named point.

Edit `case.py` to change the model. You can also run it with `python case.py`.
Each run has its own folder under `outputs/`. To read the latest saved
result without solving again, use `agentfem show latest`.
