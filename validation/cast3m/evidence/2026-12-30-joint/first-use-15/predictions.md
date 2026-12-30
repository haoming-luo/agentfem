# First-use predictions (before execution)

Use only case.py, agentfem.toml and installed CLI help. Each folder name is the run ID.
Keep all checks, nominal references/formulas and tolerances unchanged.

- ortho-vari-coq4: shellzero (SPIN=zero) should meet all seven checks. shellspin
  (SPIN=mismatch) holds nodal rotations at zero but measures drilling relative to
  membrane spin: simple shear has spin -0.0005, extension has none. Expect positive
  shear drilling work, no extension penalty, a full K work discrepancy in shear, and
  rejection of energy12 and energy23 despite successful assembly; energy34 should pass.
- elas14: beam500 (INPUT_SCALE=1) should meet the 2% RPP bound. beam375
  (INPUT_SCALE=0.75) should scale both tips of both formulations by 0.75 throughout
  the ten-station sweep. RPP should be near 25% and reject the unchanged nominal load.
- testIC20: prism499 (nu=0.499) and prism490 (nu=0.490) should both pass. Each
  has signed mean stress -100 kPa and -1 MPa at the two stages and negligible
  deviatoric stress. Isotropic free contraction predicts corner Uz = -1e-7 m and
  -9.523809524e-7 m initially, ten times those magnitudes at nu=0.490. Vary only
  the material input; the existing analytical displacement formulas already use nu.
