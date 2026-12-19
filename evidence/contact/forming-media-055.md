# Forming preview · how the figures were made

All four images are scientific plots of accepted AgentFEM frames.
The XDMF files describe the grids, times and arrays. The plotters
read HDF5 directly. A custom camera and rasterizer draw the mesh.
There is no generative image or video model in this production path.
These are not photographs or ParaView screenshots.

| Preview | Information from the solve | Display choices |
|---|---|---|
| 01 · Hemispherical stretching | 156 frames, displacement, maximum over nine section-point equivalent plastic strains and the force log | Mirror the quarter mesh, rotate the camera and shade cells for depth. Plot full punch force. |
| 02 · Strip springback | 141 fields and the final high-order edge samples in released-profile.csv. Fit over 130–165 mm in the reference coordinate | Mirror the half strip, overlay schematic punch and die lines during forming. The orange profile during release is the peak frame. The comparison angle is a published value. |
| 03 · Off-axis stamping | 84 frames, Q1 midsurface displacement, rigid punch triangles and accepted translations from the tool history | Interpolate the display surface inside each element. Draw the analytical supports with finite display lengths. Rims, edge strokes, highlights and shadows are visual aids. |
| 04 · Square cup | 239 frames, reference nodes + U, maximum over five section-point equivalent plastic strains, three signed Z force histories | Reflect the quadrant about X and Y. Plot −4 times the punch and holder forces on the sheet in kN. Fixed strain scale from 0 to 100%. No tools drawn. The final state is under load. |

## Rules for subsequent previews

1. Archive the exact input, build identity, accepted frame sequence,
   geometry, field files, tool logs and plotter. Retain SHA-256 digests.
2. Read the field association, units and section choice before naming the
   legend. Keep the range fixed across frames. State the deformation scale,
   symmetry, sign, sampling, averaging and any reference value.
3. Align tool poses, forces and fields by the same accepted increment.
   Choose existing frames for playback. Camera rotation, holds and
   nonuniform frame sampling do not represent physical time.
4. Identify reconstructed tool silhouettes and omitted parts. Keep
   speculative artwork separate from numerical evidence. Never infer
   a field from the colour of a shadow or an edge stroke.
5. Verify the headline quantity independently. Label inverse checks,
   mesh studies and experimental comparisons separately. Report missed
   experimental ranges alongside the successful numerical checks.
6. Inspect the first, transition, peak and last frames. Decode the exported
   video and GIF, check duration, units and text clipping. Prefer an
   English title and the AgentFEM wordmark. Keep a reproducible source
   bundle separate from the lightweight preview.
