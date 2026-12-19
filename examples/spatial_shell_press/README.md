# Off-centre press and springback

Use an installed 0.5.5 development build with the nonlinear shell backend.
From a fresh copy of this directory, run `agentfem run --project . --name checked`.
Use one process. The project uses only public AgentFEM calls and NumPy.

The 120 × 80 × 1 mm blank is clamped at both x ends. Its y edges are
free. A triangulated ellipsoidal punch is offset by 8 mm along y.
Two independent cylindrical supports sit at x = ±35 mm. The nominal top
clearance is 0.05 mm and the bottom clearance is 0.02 mm. The finite mesh
samples these gaps at integration points. The isotropic special case of
Hill48 uses E = 210 GPa, ν = 0.3 and linear hardening from 250 to 450 MPa
over 0.2 equivalent plastic strain. Normal and tangential penalties are
100000 and 500 N/mm³. The friction coefficient is 0.12.

The first solve moves the punch down 4 mm. During the second solve it
returns to its original position and the supports descend 2 mm. Contact
can open independently at every material point. The time coordinate
0 → 1 → 2 is a quasi-static path parameter. End clamps remain engaged.

- Open `results.xdmf` with its sibling `results.h5`. Apply Warp By Vector
  once using U and scale 1. The five SP fields refer to the through-thickness
  quadrature points. `unloaded.csv` samples the final shape at y = −16, 0, 16 mm.
- `tools/tools.json` defines the surfaces. `tools/triangles.npz` stores
  undeformed punch vertices, connectivity and facet IDs. Add the displacement
  in `tools/history.jsonl` once to recover the pose at each accepted time.
  Initial poses have no solved forces. Moments refer to the global origin.
- `peak/accepted_contact_points.vtp` contains current face positions and
  unsmoothed pressures at peak travel. Do not warp it again. Use the NPZ and
  JSON alongside it for numerical work. Ignore gaps with `outside_rim` set.
- Preserve the entire `restart/` folder. In a fresh process call `build()`,
  then `shell.load(path, path_identity="offset-press")` on `peak.json`
  before constructing `forming_step(model,shell)`. One solve advances from
  1 to 2. Start a fresh output directory and omit the checkpoint frame when
  joining the saved series. The repository's `validation/spatial_shell/restart.py`
  exercises this route.

To study geometry, change `eccentricity` to −8. The pressure centroid changes
side. To study discretization, vary `refinement` and `subdivisions` separately.
The default coarse mesh is for a quick demonstration. Use the finer mesh
results in the verification report when assessing force or residual shape.
