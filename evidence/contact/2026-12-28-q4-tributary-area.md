# Director Q4: check the line of action as well as the force

**Independent failure.** The old equal corner shares passed a total load
check but failed a moment check. On the flat trapezoid (0,0), (2,0),
(1,1), (0,1), uniform normal traction −5 gives Fz = −7.5. The pressure
acts through the area centroid (7/9, 4/9), not the average vertex
(3/4, 1/2). Mx was −3.75 instead of −10/3 and My was 5.625 instead
of 35/6. Both fixed and isochoric contact showed the error.

Integrate the reference nodal areas once. Use the same shares for
inertia, pressure and accumulation of current area from the single
centre stretch. The initial spectral bound accounts for the smallest
mass share. The material law, points per layer, contact penalty,
friction and global number of degrees of freedom are unchanged.

Run the following with an installed native build (absolute test paths
from outside the checkout, `python -m pytest -o pythonpath= -q`):

- `tests/test_q4_contact_history.py`: analytical pressure resultant,
  moment and centres of mass and rotary inertia, including cyclic
  reordering and both contact thickness modes.
- `tests/test_q4_forming_patch.py`: independent Gaussian quadrature
  for a skew blank and two saddle tools. The previous check expected
  almost zero horizontal resultant without friction. Unequal supported
  areas under sloping normals give a nonzero resultant even without
  friction. Compare all three components to the resolved normal load
  (absolute tolerance 1e-12), then check draw, hold and release.
- `tests/test_director_step.py`: the summary distinguishes a single
  cell outside its hardening table from its seven section points, and
  reports the same bounds after restart. It is not a damage indicator.

## Decision on a private full-stroke check

An independent displacement/force file gave a clear preference between
two contact envelopes for this particular mesh. The local limit agreed
better on the onset bracket, equal-travel force history and integrated
tool work. The shift of contact footprint dominated the load difference.
The centroid correction changed peak force by less than 0.1% here. Do
not use that part to set a default contact thickness. The reference did
not provide actual contact thickness, and was not an experimental test.

All nodes passed the unchanged height gate. The local stretch maximum
in one region nevertheless shifted to the neighbouring edge. Compare
fixed material segments and the accepted plastic strain range before
interpreting localized results. Neither a correct total perimeter nor
increment refinement certifies local strain.

On macOS arm64, installed CPython 3.11, unscaled mass, two complete
runs with the limited envelope took 36.40 and 32.06 seconds including
startup and output. Halving the increment changed end displacement
by 0.00431% and upper/lower force curves by 0.169% / 0.314% in relative
L² (finer reference, common travel). All repeated frames and the
post-restart history matched the continuous run. No hardware-independent
time guarantee, solver speedup ratio or cross-platform claim is implied.
