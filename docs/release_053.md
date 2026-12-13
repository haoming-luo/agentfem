# AgentFEM 0.5.3

## From forming to springback

The [draw-bend project](https://github.com/haoming-luo/agentfem/tree/v0.5.3/examples/numisheet93_draw_bend)
shows the steel, shell section, tools, friction and loading stages in one editable
case. Seat the holder, apply 175 N, draw to 70 mm and release the tools.
Resume from an accepted checkpoint and inspect displacement, rotation and
plastic strain at five thickness positions. This frictional example runs in serial.

## Other changes

- Beam and shell results use the standard project workflow. Flat plastic
  sections batch J2 and Hill material updates.
- The thermal and creep cylinders and the NAFEMS LE10 plate show how to
  define loads and boundary conditions separately from reference checks.
- Moved projects resolve their own latest run. Interrupted runs distinguish
  saved frames from a completed result.
- Higher-order continuous nodal fields on serial quadrilateral and hexahedral
  grids retain their solver nodes in the linear display mesh.

See the [verification record](reference/benchmark_architecture.md) for measured
scope. A fresh Windows/WSL2 desktop trial is tracked separately.
