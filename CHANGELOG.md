# Changelog

AgentFEM records user-visible changes here. Scientific maturity remains
capability-specific: a package release does not silently promote an
experimental formulation to a validated one.

## [Unreleased]

## [0.6.3]

- Trace engineering checks to source inputs, named quantities, units and
  independent references across the Cast3M verification library.
- Extend mixed plane strain, section and laminate mechanics, constrained
  modes, thermal contact and cell-centred heat transfer.
- Run the experimental single-point director Q4 shell on a serial CPU with
  native support. Check inertia, contact work and restart on flat sheets.
- Select velocity or stress for display independently of the displacement
  that moves the mesh. Preserve distinct displacement traces across a joint.

## [0.6.2]

- Extend a model with a UFL weak form. Use named mixed fields, nonlinear
  transients and fixed-operator second-order dynamics with the existing
  result and verification workflow. Find recipes with
  `agentfem capabilities --task "custom PDE" --json`.
- On native Windows, inventory missing kernels before solving. Install
  reviewed additions from a matching builder without a local compiler.
- Model steps default to `compute="auto"`. Eligible workloads start on CPU
  and can learn a device preference from separate, checked solves. For a
  fixed CPU reference use `compute="cpu"`. CUDA remains optional and
  experimental on one rank in FP64. Inspect `agentfem doctor --gpu --json`.
- Reuse sparse analysis across compatible implicit corrections. Keep material
  state, contact and nodal updates on the device in supported explicit solid
  steps. CUDA J2 updates can be requested independently of cuDSS.
- Press a flat Q1 plastic shell between translating tools with two-sided
  frictional contact on a single JIT-enabled CPU rank. Check the stable time
  step under load, refine from an accepted state and resume the tool motion
  and sheet together. Physical mass is the default.
- Finish earlier nonlinear implicit Euler runs with the installation that
  wrote their checkpoints. The procedure identity now records nonlinearity;
  mismatched restarts are rejected.

## [0.6.1]

- Install four native accelerators with AgentFEM on Linux and macOS via
  Conda. No separate extension installation is required.
- Check installed binaries and the Q1 kernel's GMP library before use.
  Inspect paths and conflicts with `agentfem doctor --json`.
- Review simulation fields alongside predictions in the field review example.

## [0.6.0]

- Submit an unchanged project to a configured SSH host or an existing WSL2
  distribution. Check, run, query, fetch and cancel with `agentfem remote`.
  Keep the same request ID when reconnecting.
- Resume interrupted transfers and verify returned files before making them
  visible. Open a named run offline without changing the local latest result.
- Bundle native Windows operators into fewer libraries. Check operator
  coverage against the same definitions used by the solver.
- Prevent field reductions from stalling on fresh MPI communicators.
  Ranks with empty partitions now participate in field maxima.

## [0.5.6]

- Install one native Windows x64 Conda package with precompiled forms, serial
  solvers and viewer support. Run `agentfem.cmd doctor --json` directly
  from the environment directory. Installation ends at readiness.
- Use the same project and result files on Windows, Linux, macOS and WSL2.
  Check installed form coverage before solving. Explicit PETSc and
  distributed jobs still require a compatible runtime.
- Use conda-forge or the TUNA mirror for the complete environment. Keep
  an existing installation when the chosen channel is still syncing.

## [0.5.5]

- Review a saved model, identify an empty loaded face and compare effective
  settings before running another analysis. Inspect accepted steps, point
  values and section results using the recorded run identity.
- Transfer a temperature field to supported regional history materials and
  check state identity on restart. Add transient conduction, convection
  and cylinder references with reproducible error measurements.
- Add four-node shells, solid bending checks and experimental two-sided
  sheet contact with translating rigid surfaces. Control one tool by force
  while driving another by travel. Save layer history and tool reactions.
- Add Barlat–Lian plane stress for initially flat sheets. Report directional
  and normal anisotropy separately for the NUMISHEET ’93 square cup.
- Record added inertia in supported explicit runs. Compare damage onset,
  affected volume and tool travel against an unscaled control.

## [0.5.4]

- Define a steel strip, contact properties, tools, loading, release and
  measurements directly in a project. Reuse interaction definitions,
  material tables and nonlinear controls across cases. Fixed uniform
  travel now keeps the same increment positions across restarts.
- Condense aligned Hill48 plane-stress updates, batch shell material work
  and reuse J2 tangent products. The general material path remains available.
- Reduce repeated Hex8 geometry, history and Q1 contact work in explicit
  dynamics. Execution records distinguish native calls from installed modules.
- Read signed quantities, units and field paths from the run response.
  A moved project resolves its own results. Inspect saved runs without solving
  again, even when the most recent attempt failed.
- Handle empty MPI partitions in global bounds and keep mesher output
  separate from machine-readable results.
- Preserve scalar interpolation weights for independent warped Q1 surface
  projections. Ship the example inputs required to run from source archives
  and check that the Windows project directory is writable under WSL2.

## [0.5.3] - 2026-12-12

- Define a steel-strip draw and springback directly in a standard project:
  select the shell section and material, seat the holder, apply its force,
  move the punch, then release the tools. The serial frictional case saves
  tool position and work, displacement, rotation and five layers of material
  history; the same project can resume and open its saved results.
- The hot cylinder and the pressurized creep cylinder now show both physical
  steps in `case.py`. The independent analytical checks remain separate.
  Force, length and time can be declared together so creep histories carry
  the correct work and time units without extra postprocessing.
- Field-series manifests record the shape before display padding and list
  the real heavy-data files for both single-file and live, per-frame output.
- Serial continuous nodal fields above degree two on quadrilaterals and
  hexahedra can be opened as linear display cells through the original
  solver nodes. Cell values stay with their parent cell; the display mesh
  does not change the solve.
- An editable thick elliptical plate project shows the curved mesh, rim
  supports, pressure and surface stress probe used to compare with NAFEMS
  LE10. Split-line interfaces can keep specified front nodes shared; this
  also fixes a scale-dependent duplicated crack tip in the LEFM example.
- Flat plastic shell sections reuse batched J2 and Hill material updates.
  A force-controlled shell load can publish displacement, rotation and
  selected thickness layers through the standard result workflow. An
  invalid layer selection is rejected before a resumed stage advances.
- Ordinary project checks can verify declared public API signatures from
  the installed source without starting MPI. Already loaded or dynamic
  interfaces retain their live checks.

## [0.5.2] - 2026-12-05

- First-time installations reuse a working FEniCSx environment or install
  AgentFEM and FEniCSx together. Installation stops at environment readiness.

- Recover supported contact trial-domain failures through the existing Newton
  backtracking and increment controls, preserving joint material/contact state
  and rejected-trial evidence. Unsupported geometry remains an explicit error.
  Surface-mesh J2 requests now explain the missing shell/section capability.
- Add bounded standard finite-strain J2 MPI contact for one fixed frictionless
  analytical plane on CG1 tetrahedral solids. Include shared-node assembly,
  force/energy reductions, collective failure recovery, same-partition restart
  and serial/2/4-rank installed verification. Other contact/MPI combinations
  retain their declared scope; see the 0.5.x roadmap for release allocation.

## [0.5.1] - 2026-12-02

- Add tabulated monotone isotropic hardening to small-strain J2 and its
  existing simultaneous creep composition. Reuse the material state,
  consistent tangent, global solver and checkpoint workflow; include an
  ordinary structural example and independent local/structural references.
- Extend the bounded serial 3D creep workflow with solved-temperature feedback
  from creep dissipation and reversible thermal work. The admitted route uses
  one mesh, homogeneous material and constant thermal properties. Independent
  integral, ODE and diffusion checks cover both loading signs, refinement and
  joint recovery. Delayed creep activation preserves the physical clock.
- Connect accepted same-point stress/temperature histories to existing
  creep–fatigue assessment, with independent cycle-counting and damage-integral
  examples. Synthetic reference curves verify the workflow; P92 material
  qualification remains separate from software verification.
- Preserve declared axisymmetric and arbitrary-history component names through
  standard serial XDMF/HDF output and the viewer. Improve legacy history-array
  reading without modifying old result files or requiring project adapters.
- Make interrupted inelastic solves and failed publication restore their
  accepted state consistently. Release owned PETSc resources, discard failed
  factors before retry, and reject failed linear participants before a coupled
  window can commit. Include installed continuous/restarted/output checks.
- Reduce repeated work through built-in thermal material batching, prepared
  temperature expressions, accepted Newton-trial reuse and solve-local linear
  preparation. Physical models and convergence gates are unchanged. Separate
  fixture measurements are recorded in `docs/performance_evidence.md`.
- Add a consolidated high-temperature source register, retained reference
  fingerprints and independent benchmark acceptance records. The current
  scope and remaining release gates are in `docs/release_051_verification_plan.md`.

## [0.5.0] - 2026-11-25

- Make CLI doctor observe numerical-process exit before reporting readiness.
  A 30-second health-check timeout cleans the worker process group and returns
  a structured failure instead of leaving a spinning MPI finalizer. Simulation
  budgets remain explicit; no global MPI transport override is introduced.

- Add the optional local result viewer (`agentfem-view`): browse projects, runs,
  standalone results and recent locations; inspect declared field components;
  play saved frames, manage reusable views, and export PNG/MP4 up to 4K.
  Displacement-only temporal interpolation and optional cell-color averaging
  remain display operations; source results are unchanged. Damage and stress
  retain saved-state playback. ParaView remains available for full analysis.
- Add opt-in macOS/native-Linux viewer shortcuts bound to the installed Python.
  Independent sessions survive closure of the previous project viewer; idle
  shutdown and explicit stop retain results and completed exports. macOS
  shortcuts wait for readiness and report delayed startup failures.
- Keep XDMF vector/tensor component labels interoperable with independent
  readers, without redundant Attribute children that break meshio time series.
  Unknown compact tensor ordering is not guessed. Fit-to-view uses the actual
  browser viewport; narrow-window legends leave space for orientation axes.

- Add identity-preserving nodal forces and U/V/A histories to bounded small-
  strain explicit dynamics, including MPI ownership, independent sampling,
  work/energy records and restart. Fix owned/ghost acceleration lengths.
  Add flat-INP dynamic inventory, matching Tet4/Tet10 zero-thickness seams,
  independently named HRZ/Tet15 positive-mass routes, linear stable-step
  estimation, and raw cross-solver CSV/report tools. Tet15 serial XDMF retains
  native coefficients and labels its display subdivision. These experimental
  routes are not Abaqus C3D10M equivalents; blade parity awaits original
  external inputs. See `docs/design/explicit_dynamic_parity.md` and
  `validation/dynamic_parity/REPORT.md` for verified scope and evidence.

- Make anonymous reliability telemetry explicit opt-in. Fresh, missing,
  invalid and ambiguous legacy preferences now fail closed to `off`; old
  default-enabled queues are discarded before any delivery. Preserve the
  compatible `telemetry on|off` commands, add `telemetry basic`, keep route
  selection non-authorizing, and record consent provenance in local settings.

- Finish installation at environment readiness without creating a project or
  running a simulation. Offer a first example afterward; the setup helper's
  `--first-solve` explicitly opts in. Keep real installed solves in developer
  CI. Align homepage, Windows guidance, machine entrypoints and the shipped
  skill around task-specific, progressively loaded instructions.

- Declare SciPy as a required numerical dependency, fixing upgrades into
  environments where 0.4.4's optional-extra metadata left it absent. Make
  Matplotlib and Gmsh standard installation defaults while retaining lazy
  capability imports. Align online setup, agent guidance and runtime profiles.
  Doctor now checks core imports (including SciPy's compiled linear algebra)
  and fails readiness for missing/broken dependencies, not just a missing
  compiler. Developer upgrade acceptance includes a small solve and verification;
  ordinary installation stops at readiness and offers that example separately.

- Add accepted-increment `output_every` sampling to the material-only finite-
  strain workflow, always retaining segment endpoints and continuation
  boundaries without changing physical integration or checkpoint retention.
  Reuse serial quadrature geometry-expression preparation while evaluating
  current coordinates on each recovery; keep MPI preparation unchanged.

- Distinguish this moving development checkout as `0.4.5.dev0`, with its own
  experimental capability contract; leave the published `0.4.4` tag unchanged.
  Validate release identity with full tag history in the numerical CI gate.
- Reject changed reference geometry and lossy path endpoint conversions before
  advancing, publishing or restoring a finite-strain history Step. Exercise the
  ordinary installed two-material example through pause, restart, continuous
  and sparse-output runs, including independent VTK/Warp reading.

- Connect the bounded finite-strain history Step to the existing automatic
  checkpoint policy. Count only accepted increments, save planned segment
  endpoints, preserve earlier archives on write failure, and prune only this
  Step's scheduled records after successful publication. Do not overwrite
  existing scheduled files or reinterpret I/O failure as numerical cutback.
  Validate checkpoint counts/flags/prefixes without silent truncation or paths.
  Republish a restored history boundary before advancing so a process exit
  between checkpoint and field publication does not lose that frame. Extend
  the checked XDMF continuation view with explicit `overlap="identical"` for
  exactly matching recomputed intervals; preserve strict default behavior and
  reject conflicting solution branches without modifying source data.

- Guard accepted history-material fields, time and loading against external
  mutation before continuation, output or checkpoint publication. Preserve
  increment/constraint identity. Add ordinary planned pause/result publication
  and a tested four-file CLI pause/restart example; partial paths stay explicit.
- Make material tangent-check verdicts robust to stress-unit scaling. Reject
  unrepresentable perturbations and identify one-sided differences at the
  positive-determinant boundary instead of labeling them central differences.

- Extend that material-only workflow with explicit reflection-symmetric
  plane-stress reduction: solve positive thickness stretch from `P33=0`,
  check transverse shear/coupling, and use a separately condensed in-plane
  algorithmic tangent. Preserve original full 3D material stress and tangent,
  accepted thickness history, rollback and restart. Include independent
  force-controlled history checks and actual VTK/Warp field validation.
  This is serial and per unit reference thickness, not shells or general
  anisotropic plane stress; no scalar-reduction batching speedup is claimed.
  Keep built-in J2 rejection contracts authoritative rather than allowing the
  generic material provider to bypass an unsupported solver policy.

- Add an experimental material-only finite-strain structural route through
  `model.step`: reuse the neutral `UserMaterial` contract, reference `dP/dF`,
  shared Newton runtime and committed/trial quadrature state. First admission
  is serial homogeneous 3D or plane strain with reference dead loads and strong
  displacement constraints. Physical-time cutback and atomic same-layout
  restart do not imply contact, MPI or arbitrary UMAT support. The explicit
  limited plane-stress option is described above.
  Include two replaceable educational history laws in one four-file project.
  Require a standalone H1 displacement space; reject DG and mixed subfields
  rather than omitting their interface or pressure equations.
- Publish this route's accepted displacement/stress/state frames on one mesh,
  with explicit quadrature-to-cell recovery and closed HDF5 frame files.
  Inventory only the index's referenced data; reject output-name collisions.
  Check actual VTK reading and warping, not just file existence. Optional
  stored energy remains distinct from work or a general energy balance.
- Recognize explicitly declared Step lowerers in project upgrade advice.
  Do not recommend recursive `model.step` inside `add_step` registration;
  retain scientific warnings and recommend the shared writer for custom loops.

- Add explicit-unit, time-resolved creep-damage integration over declared
  dwell intervals, retaining source sampling and interval contributions.
  Reject extrapolation, double-counted holds and invalid rupture relations;
  preserve the existing block/interaction APIs and constitutive state.
  Check published rainflow counting and fix small-range reversal loss from
  slope-product underflow without changing normal engineering conventions.
  Zero-fatigue JSON records use an explicit no-counted-damage status rather
  than a nonstandard infinity token or an infinite-life claim.
  Add independent nonuniform shear references with simultaneous active
  plasticity/creep, separating spatial convergence from time-integration bias.
  Include a prescribed spatial-temperature reference and reject invalid
  coupled quadrature inputs/returned arrays before publishing trial or response.
  Reuse the existing residual-only plastic update during local backtracking
  instead of calculating unused tangents; retain the complete accepted tangent.

- Require creep/fatigue damage points to lie within the supplied interaction
  diagram's domain, including the zero-fatigue creep-axis case. Reject invalid
  imported damage and expose the limited acceptance scope in result metadata.
  Add independent structural relaxation, cyclic-loop and time-fraction checks.

- Reject history materials from inferred stateless linear elasticity/dynamics
  dispatch even when they expose elastic moduli. Preserve explicitly supplied
  operators and the dedicated stateful providers.

- Add bounded scalar Coffin-Manson-Basquin strain-life assessment with required
  calibration range/provenance and explicit uncorrected-mean assumption;
  reuse existing rainflow and creep/fatigue assessment without altering FEM state.

- Add an experimental simultaneous creep/J2-or-Chaboche material on the existing
  physical-time implicit Step. Keep joint history, consistent tangent, thermal
  input, cutback and restart together; expose separate plastic work/storage/
  dissipation channels. First admission is serial homogeneous 3D small strain,
  not contact, MPI, damage or industrial-life validation.

- Restore the entire live creep Step after a failed checkpoint load, including
  displacement, trial/accepted state and time/energy ledgers. Preserve the
  nonzero flow derivative in the zero-stress linear-creep tangent.

- Reuse the implicit creep lifecycle for an experimental hyperbolic-sine flow
  branch, including a safeguarded local corrector, analytical tangent and
  scalar/batch parity. Preserve the power-law constructor and archive identity;
  this does not add coupled plasticity, damage or contact admission.

- Add `results.join_xdmf_segments` for a checked, lightweight reference-mesh
  continuation view without copying heavy data. Reject conflicting overlap,
  mesh/schema changes and missing declared stations before publication.
  Visualization coverage remains distinct from physical/restart continuity.

- Reject non-real contact tangent payloads and overflow during duplicate COO
  accumulation before flushing or modifying the bulk PETSc matrix. Preserve
  the existing single-call sparse insertion, joint rollback and continuation;
  no contact law, tolerance or default solver policy changes.

## [0.4.4] - 2026-10-27

- Publish a bounded contact and reliability update, not a promotion to general
  commercial contact parity. Keep periodic J2/contact, selected faceted Coulomb
  contact and plane augmentation experimental, with one geometry/friction/MPC
  admission matrix and explicit unsupported combinations.

- Publish selected accepted response frames through immutable per-frame HDF5
  files and an atomically replaced XDMF index. Readers can inspect completed
  frames during a run; restart writes a new time-continuous segment and preserves
  the original files. Recover a validated partial index from supported interrupted legacy
  output. Missing historical fields cannot be reconstructed from scalar history.

- Add the affine J2 accepted energy ledger: distinguish elastic/hardening
  storage, plastic/friction loss, penalty potential and external work. Reduce
  unused tangent assembly and whole-field copies in scalar observers while
  preserving legacy observers and accepted-state ownership. A bounded path
  refinement diagnoses work-integration error; it does not establish spatial
  independence or general first-law closure.

- Simplify Windows onboarding to WSL, a checked Ubuntu distribution and the
  numerical environment. Honor explicit mirror selection, retain existing
  installations and provide one manual action at a blocked stage. Help and
  version discovery no longer initialize MPI. Script/platform CI is separate
  from fresh Windows/WorkBuddy field acceptance.

- Verify release-contract contents against package metadata even without a
  supplied tag; a correctly named file cannot disguise a stale target version.
  Report which checks actually ran rather than implying installed-use
  acceptance from a source-only check.

- Offer lossless binary history companions for long runs, with checked
  inventory/hash/shape and lazy data-only readers. Keep scalar histories,
  field frames and restart state separate; storage savings do not imply a
  whole-simulation speedup.

- Reject unassembled weak/contact boundary models for small-strain J2,
  Chaboche, power-law creep, quasistatic/harmonic Maxwell and provider-neutral
  small-strain Steps during both capability inspection and execution,
  including compatibility builders. Previously native material routes could omit these
  registered contributions, while the provider-neutral route advertised
  support before rejecting construction. Keep the finite-strain contact
  capability separate; do not silently substitute materials or kinematics.

- Reuse the trial elastic spectrum in batched finite-J2 plastic-gradient
  reconstruction instead of factoring the reconstructed elastic gradient again.
  Preserve the scalar reference, constitutive law, tangent and state contract.
  Independent cyclic/rotation/conditioning checks and an alternating global
  periodic-contact comparison accompany this execution optimization; its bounded
  timing result is not an explicit-composite or universal speedup claim.

- Include reference positions and integration-measure metadata in accepted
  implicit contact-point output. Keep current slave positions, tool projections
  and raw nominal pressure distinct. Older external providers remain compatible;
  mixed providers never produce a fabricated or partial reference-coordinate
  array. Independent P2/Q2 polynomial force, moment, virtual-work and tangent
  checks accompany spatial diagnostics, not a mesh-independence claim.

- Reject fractional/boolean increment counts and nonfinite or nonnumeric
  automatic-incrementation controls before solving, instead of truncating a
  requested fixed path or admitting invalid stopping/growth conditions.
  Preserve valid Python policy summaries and default checkpoint identity;
  accept NumPy numeric scalars with JSON-safe normalization.

- Correct quadrature-to-DG0 recovery on non-affine and curved meshes: include
  the mesh Jacobian in physical cell averages, retain discontinuities and raw
  integration-point state, and identify the averaging measure in result
  metadata. Check owned cells before MPI publication; invalid local measures
  reject collectively. Analytical quadrilateral, Hex8 and curved-triangle
  checks and empty-rank MPI checks accompany the correction.

- Add opt-in managed preconditioner reuse for serial affine Newton: retain the
  current tangent, use an earlier LU/ILU only as a GMRES preconditioner, verify
  the true linear residual, and retry once with a fresh preconditioner if
  needed. Preserve default solver/checkpoint behavior and reject unsupported
  adapters. Retained material response and attempt-owned linear workspace
  reduce repeated work without introducing another state owner.

- Add opt-in, safeguarded `acceleration="aitken"` to experimental plane normal
  augmentation. Reduce repeated converged Newton solves without changing
  contact acceptance, penalty, loading or work semantics. Keep the default
  update unchanged, identify accelerated checkpoints, and record outer-update
  diagnostics. Independent plastic pressure, cyclic work, rollback and restart
  tests accompany a bounded repeated-timing benchmark, not a general speed claim.

- Fix accepted contact-point output for cyclic prescribed motion: validate tool
  pose against the resolved Step amplitude, not the normalized Step coordinate.
  Record both independently and reject stale/nonfinite pose samples before
  writing. This applies to ordinary penalty contact as well as augmentation.

- Extend experimental serial P1 finite-J2 normal augmentation to prescribed
  translation of one analytical plane. Preserve material-side multiplier
  identity, distinguish tool work from numerical relative-gap work, and
  jointly restore tool pose, plastic history, pressure and the accepted
  ledger. Add a public compression/unloading/recontact example and independent
  scalar, tangent, refinement and restart checks. One bounded periodic-MPC
  route is also admitted when reduced normal rows have disjoint nonzero
  supports. Rotating/curved tools, friction, general MPC and MPI augmentation
  remain unsupported.

- Record accepted signed normal-contact work for the experimental serial
  fixed-plane finite-J2 augmentation route. Keep its discrete absolute-work
  bound, open-gap contribution and raw/contact-aware energy residuals separate
  from stored energy. Joint restart/rollback and cyclic increment refinement
  are checked; absent legacy work history stays unavailable. This does not
  promote curved augmentation, MPI or automatic energy verification.

- Develop a bounded serial implicit rigid-contact candidate for finite-strain
  J2: shared Newton residual/tangent, prescribed-tool force and work, reviewed
  faceted and convex geometry branches, friction State, atomic restart, raw
  accepted-point output and fail-closed unsupported combinations. Keep its
  Hertz and installed-wheel checks as experimental evidence, not an Abaqus
  equivalence or a general-contact claim.
- Supply opt-in GMRES/GAMG with reference rigid-body near-nullspace modes on
  the compatible serial displacement/contact route. Preserve the direct solver
  default and report the actual preconditioner attachment in Step evidence.
- Report the underlying finite-J2 Newton, linear-solve, line-search or
  non-finite-residual rejection when a fixed increment fails or automatic
  cutbacks are exhausted, while preserving the accepted-state rollback.

## [0.4.3] - 2026-10-17

- Compose experimental serial three-dimensional finite-strain J2 with one
  frictionless analytical-plane or bounded triangulated rigid-tool contact
  Operator in the ordinary Newton Step. Reproject each faceted trial, add the
  current planar-branch residual/tangent, and retain accepted tool
  force--moment--work, material state and checkpoint identity. Prescribed
  normalized translation/rotation shares the Step load path. Reject active
  noncoplanar edges, periodic MPC plus contact, friction, distributed implicit
  assembly and other unverified combinations rather than silently ignoring
  them. Plane-limit, no-traction motion, three-axis rotation, sensitivity and
  rollback checks do not establish industrial curved-die validation.

- Consolidate checked array-mesh import and ordinary project execution,
  including sibling imports and failed-run evidence. Report WSL storage and
  runtime conditions without moving user projects or changing scientific
  controls. Reuse checked explicit body/contact transport and worker
  validation; short-run startup improvements are not a full-run speed claim.

- Make release identity checks compare files rather than ZIP/tar directory
  records. Repaired Linux wheels may contain explicit directory entries; these
  are not runtime payload mismatches. File hashes and installed-wheel smoke
  remain required before publication.

- Stream selected accepted response fields as a single-grid process time series,
  independently of history and checkpoint cadence. Fixed mesh geometry is shared;
  restart segments preserve the original schedule without changing integration.
  Reuse scheduled endpoint checkpoints and optionally prune only owned current-run
  checkpoints after successful completion/export with final payload integrity checks.

- Add experimental declared strain-history VUMAT runtime: named parameter
  bounds, arbitrary history width, explicit unused-channel/kinematic/work
  semantics, generated native fusion, original-source repair and inspectable
  identity. Reuse existing build cache, material transactions and native Hex
  execution instead of project-specific wrappers. No general VUMAT compatibility,
  stability certificate or whole-run speedup is implied.

## [0.4.2] - 2026-10-14

### Reviewed user-material sources

- Add an experimental legacy 3D VUMAT batch bridge with explicit physical
  inputs, arbitrary state/field counts, tensor shear, trusted GNU Fortran
  compilation and integrity-checked caching. This is material-point transport,
  not automatic global Abaqus compatibility. No tangent, stable increment,
  kinematics or unavailable energy is invented.
- Fix immutable zero-width material-array revalidation and slicing, including
  empty field-variable channels; retain input ownership and bounds checks.

### Installed project execution

- Isolate project arguments from `agentfem run` options, support explicit
  `-- CASE_ARGUMENTS` forwarding (including MPI), and resolve sibling imports
  as for an ordinary Python script. Restore interpreter state after execution.
- Persist unsuccessful case `SystemExit` and interruption as failed execution
  evidence; retain planned-pause status instead of announcing completion.

### Experimental Hex8 and nonmatching interfaces

- Promote material-independent native body execution, batched Q1 contact
  geometry, joined worker dispatch and accepted reporting to installed core
  factories. Keep trusted user-material code separate; worker budgets are
  execution choices, not universal performance guarantees.
- Admit explicit fixed, initial-reference and provider-bounded target-increment
  numerical mass policies on the bounded serial response-Hex route. Inventory
  body/bond/contact/viscosity roles, require an added-mass budget and report
  physical versus numerical mass and reference increment controllers. Do not
  infer a nonlinear-path stability certificate from initial elastic data.
- Expose detached accepted material variables by state-schema name and
  per-contact force/moment/work/coverage records. Honor model-configured
  histories in ordinary `run`; dyadic retries publish custom observations only
  after successful macro acceptance. Retain subincrement work and rollback.
- Expose accepted elastic-bond resultants, current-coordinate moments and
  reference-frame opening/slip without advancing state. Report trace and
  integration areas separately, without treating their ratio as overlap proof.
- Extract explicitly bilinear Q1 boundary traces from tagged FEM boundaries;
  map serial degree-one input-node identity through backend entity layouts.
  Preserve coincident independent nodes instead of guessing by coordinates.
- Exercise independent elastic bonding plus unilateral compression contact
  under opening, closure and mixed shear. Preserve the declared contribution
  policy; these checks do not assert vendor cohesive-contact equivalence.
- Add bounded distributed finite-Hex elastic bonding plus a separate moving
  plane through ordinary Step. Own each reference integration point once,
  reuse sparse trace/force exchange and joint energy/restart. Verify elastic
  and finite-J2 bulk against serial execution, stable-step agreement and atomic
  failure recovery. Reference geometry remains replicated; no implicit MPI
  interface, damage, repartitioned restart or VUMAT equivalence is claimed.
- Harden the existing sparse cohesive exchange before reuse by nonmatching
  interfaces: collectively reject invalid ownership, payloads and component
  conventions before numeric communication. Empty consumers retain the same
  gather/transpose-scatter virtual-work contract. This does not yet enable
  distributed nonmatching assembly.
- Admit distributed finite-Hex material plus one translating-plane contact,
  without a bonded interface. Verify serial/parallel agreement, same-partition
  restart, empty ranks and collective rollback. Reject inconsistent contact
  descriptions and corrupt outer records before entering nested MPI restores.
- Compose a serial equal-stiffness nonmatching elastic bond with an external
  translating-plane contact through the ordinary finite-Hex Step. Reject shared
  trace nodes; no failure/contact switching is inferred. Verify the summed
  stability restriction, independent four-mass dynamics, temporal convergence,
  plastic energy and exact joint rollback/restart. Add a Gmsh example.
- Preserve nested numeric material State through contact checkpoint/rollback
  wrappers and inherit its restart restrictions. Reuse accepted material force
  for reaction queries instead of reintegrating history at zero increment.
  A private serial finite-material/moving-plane composition passes work/energy,
  time refinement and restart tests. A follow-up ordinary-Step candidate admits
  one serial frictionless fixed/translating plane and rejects broader
  combinations; an independent compression ODE and native finite-J2 example
  check response, accepted plastic work and recovery.
- Accumulate accepted tool work once per commit and use immutable station
  references for in-memory contact rollback. Durable checkpoints retain the
  complete history; no constitutive integration or verification is skipped.

- Allow a reviewed external material to supply a signed, reference-configuration
  `FirstPiolaTangentEnvelope` for bounded finite Hex8 initial-step selection.
  Enforce stretch-domain/tangent checks and restart identity. This is provider
  evidence, not general nonlinear stability or adaptive stepping; native finite
  J2 still needs its explicit caller ceiling. New distributed envelope acceptance
  is tracked separately from the previously verified caller-ceiling route.

- Add a uniform-gradient, one-material-point Hex8 policy to ordinary
  `model.step()`, with stiffness hourglass control, positive lumped mass,
  isotropic/rotated orthotropic small-strain elasticity and bounded finite
  history-material execution. Preserve DOLFINx mesh/DOF ownership and the
  existing explicit Procedure; imported C3D8R remains `topology_only`, not an
  automatic formulation or material conversion.
- Add fixed coplanar nonmatching P1 and affine planar Q1 bonding with checked
  common-refinement coverage and work-conjugate assembly. Q1 faces retain their
  bilinear basis. The finite-strain composition admits only equal normal and
  tangential elastic stiffnesses; interface execution remains serial.
- Separate accepted physical storage, material dissipation, artificial
  hourglass energy and prescribed-motion work. Optional unsmoothed DG0 fields
  read accepted material state without reintegration or cross-material
  smoothing. Reject field-name collisions instead of replacing physical data.
- Extend numeric auxiliary checkpoints to same-partition finite-Hex MPI
  recovery, including empty partitions, joint rollback and collective
  time-input failure. Preflight the entire checkpoint-retention deletion set.
  Cross-partition material/interface recovery is not implied.
- Reduce geometry, prescribed-DOF and spectral-tangent overhead without
  changing quadrature, constitutive equations or acceptance checks. Independent
  manufactured, cyclic and installed-use checks complement capacity and
  workload-specific performance evidence. General finite stability estimates,
  viscous/relaxation hourglass laws, damage/deletion, mass scaling and forming
  contact composition remain outside this experimental slice.

## [0.4.1] - 2026-10-09

### Thermoelastic coupling experiment

- Add experimental `studies.coupled_thermoelastic()` and a typed ordinary
  `model.step()` provider for shared-mesh 3D SI small-strain thermoelasticity.
  Explicit participant loads and strong boundaries enter one accepted
  lifecycle, with input-bound portable restart, final-state XDMF at physical
  time and rank-reduced performance evidence. Accepted-window progress and
  retained checkpoints reuse the existing policies. Public 1-to-2-to-1 recovery
  and independent smooth-mode spatial/time convergence pass. General first-law
  validation and transient field-series output remain outside this scope.

- Add an explicit three-dimensional reversible heat-feedback Operator, with
  constant-strain capacity semantics and early geometry/time/measure checks.
- Add a bounded staggered thermoelastic verification prototype against an
  independent mixed-space block solve and a closed-form uniform solution.
  Includes outer-failure rollback, MPI-global residuals, fixed under-relaxation,
  prepared-matrix reuse and explicitly limited energy identities. The ordinary
  provider reuses the physical Procedure, not the geometry-specific oracle.
- Extend the private experiment with signed inward heat, prescribed-temperature
  residual reactions and prescribed-dilation path work, separately from the
  backward-Euler quadratic identity. Reuse the transient checkpoint envelope
  for joint accepted fields/history, trial-write rejection and atomic staged
  recovery; the ordinary experimental provider now reuses this physical-state
  lifecycle without carrying the benchmark's independent reference fields.
- Preserve linear-form arity for exactly zero eigenstrain/thermal expansion
  and scalar/vector/tensor result projection, including zero-temperature-rise
  standard result output.
- Invalidate PETSc solution-vector cache state before a prepared linear solve
  after possible NumPy field edits; zero-RHS solves must not preserve stale
  nonzero values. Matrix assembly/factorization reuse is unchanged.

### Sequential field handoff

- Roll back accepted transfer evidence together with nodal fields after a
  rejected downstream solve. Extend the hot-wall example with explicit heat
  restart, recipe checking and upstream checkpoint provenance; retrying
  elasticity does not rerun completed heat increments.
- Add a multi-material sequential regression with different conductivities,
  temperature-dependent moduli and exact unsmoothed cell-average stresses.
- Engineering predefined fields now reject silent cross-mesh/space/component
  mismatches, allow explicit same-mesh interpolation, and stage assignments
  atomically across MPI ranks. Optional source/target times must match.
- Add explicit nodal field transactions around sequential solves, restore
  predefined fields after failed lowering, and retain construction-time field
  transfer evidence in results. This does not claim a combined coupled restart.
- Preserve unnamed inherited model constraints in engineering configurations,
  and retain zero-source form arity/domain for pure prescribed-temperature
  steady heat problems.
- Normalize public temperature-field wrappers consistently in temperature-
  dependent elasticity, including stress recovery after a structural solve.

### Transient lifecycle maintenance

- Preserve cumulative matrix/RHS/solve counts when a first-order or implicit
  dynamics Step releases its prepared system and continues. Both Procedures
  now share one private evidence ledger without changing integration formulas
  or the public result schema.
- Reduce Python allocation in the per-increment boundary identity guard using
  exact array-byte snapshots. Changed constrained indices and ownership remain
  detectable; no checks are skipped and no time-input policy is relaxed.

## [0.4.0] - 2026-10-08

### Added

- Extend the DOLFINx contact trace from tetrahedral CG1 triangle faces to
  hexahedral Q1 quadrilateral faces. The new route uses four-point tensor Gauss
  integration, evaluates the bilinear surface Jacobian at every point, retains
  partition-independent facet/point identity under MPI, and enters the same
  explicit contact residual, force, energy, friction, and checkpoint contracts.

- Add an optional `meshio` boundary for imported rigid triangle tools. The
  loader requires an explicit coordinate scale, binds the source SHA-256,
  welds only exact duplicate vertices, canonicalizes point/facet ordering,
  and exposes an explicit whole-surface normal flip. Mixed or non-triangle
  topology and invalid manifold/orientation/quality evidence fail before
  contact search. Imported tools reuse the existing triangle BVH, explicit
  contact, friction, MPI, and checkpoint contracts rather than introducing a
  file-format-specific solver. Ordinary rigid contact pairs automatically use
  the deterministic local BVH in serial and the partitioned routed BVH under
  MPI, while the Model continues to own geometry rather than search machinery.

- Preserve accepted closest-point evidence in explicit-contact checkpoints by
  stable global slave-point ID. Master facet identity, barycentric coordinates,
  closest point, normal, gap, validity, and status now form one rank-canonical
  snapshot that can be restored onto a different MPI partition. Corrupt or
  geometrically incompatible evidence is rejected before existing State is
  mutated. Restored evidence supports audit continuity only: the next residual
  evaluation still performs exact search and never reuses a stale gap or
  normal for force assembly.

- Add separated time- and space-refinement evidence for the finite-sliding
  solid bridge. The time study halves both stage increments while preserving
  physical duration; the spatial study retains the refined increments and
  duration while increasing the in-plane trace resolution. Friction
  dissipation changes by less than the declared tolerance, facet crossing
  remains active, and energy error does not grow. The certificate is labelled
  refinement evidence rather than an unsupported observed-order claim.

- Add a real two-stage tetrahedral-solid bridge to the fixed public
  Abaqus/Explicit finite-sliding protocol. The ordinary finite-strain Explicit
  Procedure now applies the published 500-unit normal resultant against a
  bounded tessellated tool, accepts and
  atomically transfers frictionless preload State, activates `mu=0.3`, and
  completes the published 0.1-unit rigid slide. Serial and two-rank tests close
  the normal resultant, 150-unit Coulomb force, action--reaction, projection,
  stable-facet migration, positive friction dissipation, and energy gates. The evidence is explicitly
  labelled a protocol bridge, not a pointwise reproduction of the B31 source.

- Add a fixed external finite-sliding contact verification contract from the
  public Abaqus/Explicit deformable-body/rigid-surface family. The contract
  preserves the two-stage normal-contact then frictional-sliding protocol,
  fixed source parameters and URLs, and a fail-closed assessor for normal
  balance, the Coulomb cap, action-reaction, projection validity, finite-slide
  facet crossings, and nonnegative dissipation. It is recorded honestly as a
  defined external gate with component evidence; the complete deformable FEM
  comparison and refinement evidence remain pending.

- Connect registered `RigidContactPair` assets to the ordinary finite-strain
  Explicit Procedure. One or more pairs now lower through reviewed DOLFINx
  traces without user-authored residual plumbing; body, cohesive-interface,
  and every normal/tangential contact stiffness enter one additive spectral
  stability estimate before `dt` is selected. Accepted contact force, moment,
  prescribed-tool work, potential, friction dissipation, projection/friction
  State, checkpoint/restart, progress, and `SimulationResult` evidence remain
  in their existing owners. Mass-proportional damping now transparently
  forwards the wrapped residual's time, stability, contact-energy, and progress
  contracts instead of hiding moving-contact State. The route stays
  fail-closed to its reviewed three-dimensional tetrahedral-CG1 or
  hexahedral-Q1 slave trace and rigid-surface scope.

- Make preload-to-Explicit transfer initialize stateful contact at the
  transferred accepted boundary before evaluating equilibrium. This closes
  the normal-preload to moving-friction transition used by staged contact
  protocols. The transfer snapshots both second-order and residual State and
  restores both if initialization, projection, or equilibrium validation
  fails; uninitialized friction State is now a valid internal snapshot rather
  than an uncheckpointable half-state.

- Correct mass-proportional damping assembly under MPI: the lumped diagonal
  and PETSc residual use owned degrees of freedom while a DOLFINx velocity
  array also carries ghosts. Damping force and power now consume the owned
  interval only, avoiding layout rejection and duplicate ghost work.

- Add one Procedure-owned explicit-stability composition contract. Body,
  material, cohesive-interface, and contact estimators now contribute named
  equivalent spectral upper bounds; the Procedure adds those bounds before
  converting them to a central-difference time increment and applies the
  safety factor once. The finite-strain cohesive route no longer uses the
  unsafe shortcut of taking the minimum of separately derived body and
  interface time limits, while its historical summary fields remain
  available together with the new contribution evidence.

- Replace the cadence-sensitive V3 crack guardrail with an end-loaded
  precracked strip, a representative speed fitted over a fixed physical path,
  and an explicit disconnected-failure metric. Per-increment simultaneous
  threshold crossings remain visible diagnostics but no longer masquerade as
  proof of a contiguous crack front.

- Add an MPI-consistent explicit contact stability screen derived from the
  contact trace, normal/tangential penalty stiffness, Coulomb pressure-cap
  coupling, and the actual lumped displacement mass. A mass-scaled absolute
  row-sum bound conservatively limits the contact contribution to the
  central-difference spectrum, includes ghost-to-owner contributions, records
  its derivation in result metadata, and adds it to a supplied body/material
  spectral bound before selecting the time increment. Taking the smaller of
  independent body and contact time limits is explicitly rejected as an
  unsafe composition. A stricter caller ceiling remains authoritative, and
  automatic screening is fail-closed for curved-normal projectors whose
  geometric stiffness is not represented by this bound.

- Promote the bounded penalty-Coulomb law into the reviewed DOLFINx explicit
  contact Operator. Stable slave IDs now drive objective slave-minus-master
  displacement increments for fixed, translating, or rotating rigid tools;
  normal and tangential residuals, rigid force/moment, stick/slip counts,
  recoverable penalty energy, irreversible sliding dissipation, and separation
  release enter one accepted-state lifecycle. Friction history checkpoints are
  rank-canonical and restore by global point identity, including empty MPI
  shards. The automatic contact-only spectral screen includes both normal and
  tangential penalty stiffness; an exact global eigenvalue estimate and an
  implicit tangent remain explicit later gates.

- Add the first Procedure-consumed general-contact slice for explicit
  dynamics. A reviewed DOLFINx tetrahedral-CG1 slave trace can now perform
  exact projection, evaluate the solver-neutral frictionless penalty law,
  assemble nodal contact residuals through PETSc ghost ownership, and enter
  the existing central-difference update. The route records MPI-global force,
  reaction, moment and conservative-potential evidence, enforces a declared
  contact stability limit, and accepts or rolls back projection State with the
  time increment. It remains fixed-surface and frictionless; moving-tool work,
  automatic contact spectral estimation and an implicit tangent are explicit
  later gates.

- Begin the 0.4 foundation with separate analytical rigid-surface and
  prescribed rigid-motion assets. The bounded frictionless contact route now
  supports normalized translation and 2D/3D rotation, reconstructs resultant
  force and moment, integrates their accepted path work, closes that work
  against bulk plus contact stored energy, and restores moving geometry and
  work history from nonlinear checkpoints.
- Add the solver-neutral rigid-surface projection contract with immutable query
  points, closest points, outward normals, signed gaps, validity, method and
  optional entity identity. Analytical planes provide exact orthogonal
  projection under prescribed motion, and moving-contact results independently
  audit nonzero-reaction nodes through the same contract.
- Add a reviewed three-dimensional oriented-triangle surface with stable facet
  identity, geometry fingerprint, scale-aware degeneration checks, duplicate,
  non-manifold and orientation rejection, prescribed rigid motion, bounded
  closest-point queries, and explicit no-candidate/ambiguous statuses. Its
  exhaustive projector is a reference oracle; general contact remains gated on
  the parallel search backend.
- Add exact analytical projection assets for 2D circles, 3D spheres and 3D
  infinite circular cylinders. Interior/exterior admissible sides are explicit;
  non-unique center/axis queries fail with `singular_projection`; equivalent
  infinite-axis representations share one stable geometry fingerprint. These
  assets remain projection-only until their contact lowering is independently
  promoted.
- Add a deterministic process-local AABB/BVH broad phase for reviewed triangle
  surfaces. It preserves the exhaustive oracle's exact closest points,
  equidistant ambiguity and stable facet identity while reporting visited-node
  and exact-facet work counts. Distributed ownership remains a later gate.
- Bind triangle closest points to stable facet IDs and geometry fingerprints
  with immutable barycentric local coordinates. Invalid or ambiguous
  projections publish NaN coordinates, preparing finite-sliding state and
  restart without prematurely changing the contact Operator.
- Add a correctness-first distributed triangle search. Stable facet IDs are
  partitioned without replication in each search object, rank-local BVHs
  exchange queries and nearest-candidate evidence collectively, and the final
  point, normal, ambiguity status, facet ID and barycentric coordinates match
  the exhaustive global oracle under two MPI ranks. Communication volume is
  reported explicitly; scalable neighborhood routing remains a later gate.
- Add deterministic spatial-centroid facet partitioning and a two-stage sparse
  rank-AABB search. The first exact candidate supplies an upper bound, after
  which only rank boxes that can still tie or improve it are queried. The
  routed path is checked against the all-gather oracle for separated queries,
  partition seams, ambiguity, distance limits and rigid motion. It reports
  avoided messages and currently labels its Python-object all-to-all transport
  as an optimization boundary rather than claiming packed production MPI.

### Fixed

- Normalize static force-balance error by the individual natural, strong-
  reaction, and provider-reaction channels. Self-equilibrated moving-contact
  systems with zero natural load no longer turn roundoff-sized residuals into
  a misleading unit relative error.

## [0.3.8] - 2026-09-29

### Added

- Add an installed-wheel extension gate that builds an independent companion
  distribution, discovers it through the public provider entry point, executes
  the ordinary Model -> Procedure -> Result/Verification lifecycle, and proves
  that AgentFEM core was not patched.
- Add candidate-bound fresh-agent trial bundles. The immutable contract binds
  the exact wheel, source commit, task, review instructions, command sequence,
  project source, result, transcript and explanation; stale or path-escaped
  evidence is rejected rather than promoted.
- Add atomic, MPI-portable checkpoint/restart to the ordinary incremental
  nonlinear Procedure and wire it through the bounded rigid-obstacle contact
  Step. Accepted solution, load coordinate, fixed/automatic increment ledger,
  next increment, execution events, and provider-dual force/coordinate history
  now move as one accepted-state transaction. Accepted natural-load work,
  bulk strain energy, and contact-potential history use the same transaction
  and survive 1-to-2 and 2-to-1 rank restoration. Scientific identity binds
  the mesh/function space, loads, constraints, time-input plan, solver,
  incrementation controls, and named history recorders.
- Close the bounded rigid-contact conservative ledger for proportional dead
  loads with zero prescribed motion. `SimulationResult` now reports accepted
  natural-load work, provider-dual work, bulk strain-energy change, contact-
  potential change, and their balance. Time-varying loads or nonzero prescribed
  motion remain explicitly unavailable instead of publishing partial closure.
- Add the first bounded contact route: frictionless small-strain contact with
  one fixed rigid plane, a conservative one-sided penalty potential, exact
  residual/Jacobian ownership, provider-owned nodal reaction and global
  resultant, penetration/contact-energy diagnostics, and serial/two-rank
  force-balance evidence. Surface search, friction, moving obstacles, and
  deformable-to-deformable contact remain explicit promotion gates rather
  than hidden approximations.

### Changed

- Type time-dependent inputs by their right-hand-side, operator, state, or
  output effect. Linear implicit dynamics and implicit-Euler heat transfer now
  reuse a prepared matrix only for compatible effects, refresh automatically
  for operator/state changes, reject explicitly unsafe reuse, and record the
  decision in result evidence. Nonlinear heat transfer remains explicitly
  per-step assembled rather than entering a misleading reuse path.
- Bind the complete time-input plan in transient checkpoint schema v5. Restart
  now rejects changed input identities before field mutation, and callbacks
  without a stable identity cannot publish a misleading restart archive.
- Start the 0.3.8 architectural-foundation cycle with six explicit promotion
  gates: mesh--element--space compatibility, fail-closed mesh quality,
  typed time-input effects, complete constraint force--work--energy duals,
  unified MPI result/state/checkpoint identity, and an independently installed
  provider that extends AgentFEM without modifying core.
- Promote the `triangle6`, `quad9`, `tetra10`, `hexahedron20`, and
  `hexahedron27` neutral-geometry import routes after real meshio/XDMF/DOLFINx
  reads, coordinate-element identity checks, quality audits, and P2 affine
  patch tests. Keep `quad8` conditional and replace its low-level DOLFINx read
  failure with a maturity-aware diagnostic.
- Promote the six-node `wedge` neutral-geometry route after real external-file
  import, coordinate-map quality, affine-patch, unified-output, and two-rank
  partition evidence. Keep `wedge15` and `pyramid` conditional; the latter is
  available as a DOLFINx runtime topology but is rejected by the current XDMF
  reader.

## [0.3.7] - 2026-09-26

### Added

- Add explicit thermal/prescribed eigenstrain assets, region-aware
  multi-material lowering, physical thermoelastic stress recovery with
  `E_TOTAL`/`E_EIGEN`/`E_MECH`, exact material-partition validation, point
  supports and rigid-mode audits, portable manifest readers, and Campaign
  artifact-hash audits that invalidate corrupted resume records. Declared
  consistent units now propagate into ordinary static result-field manifests.
- Add multilayer woven-reinforcement assets with stable layer identities and
  varying fibre frames, standard in-plane membrane lowering, unambiguous
  per-layer result fields, explicit same-orientation physical-layer grouping,
  objective separation of in-plane and normal fibre
  curvature, a local four-channel fibrous-shell energy/tangent contract, and
  an objective three-dimensional surface-deformation lift for embedded fibre
  frames, plus explicit forming-limit screening. Global fibrous-shell,
  contact, and wrinkle-validation gates remain explicit.
- Add a machine-readable fibrous-shell-foundation benchmark that binds the
  objective kinematics, four local constitutive channels, explicit physical-
  layer grouping, standard membrane solve, and per-layer result identity to
  executable acceptance criteria without promoting an unavailable shell.
- Lower the nine operator-owned fibrous-shell measures to one UFL potential
  and its conjugate resultants so a future mixed element can obtain a
  consistent residual and Jacobian without duplicating constitutive logic.
- Add the matching objective UFL kinematic hand-off: surface displacement,
  material director, and independent warp/weft fields produce the fixed nine
  generalized measures while compatibility remains owned by the operator.
- Define the no-slip mixed-field compatibility residual without a hidden
  penalty: one unit-director equation and exact warp/weft convection, with
  implied fibre unit length and tangency retained only as diagnostics.
- Add replaceable plane-stress ply-strength assessment with sign-aware maximum
  stress, Hashin and explicitly parameterized convex Tsai--Wu modes, exact
  proportional first-failure factors, and automatic material-axis evaluation
  at every stable laminate section point.
- Add a norm-aware, basis-invariant discrete inf-sup diagnostic that reports
  the normalized constraint spectrum and rank for one mixed discretization
  plus a three-or-more-level study contract with minimum-beta and endpoint-
  decay evidence and caller-declared acceptance thresholds.
- Add partition-aware interior-facet cell neighbourhoods with both cell-local
  facet positions, verified ghost adjacency, and translation-invariant
  centroid/facet geometry. An affine-exact scalar/vector center-line
  difference and rank/condition-audited local-tangent least-squares gradient
  now establish the first discrete reconstruction operators for future
  rotation-free neighbouring-element shells and DG. Geometry SVD and compact
  sparse neighbor weights can be cached once and reapplied across fields; the
  same operator now exposes an exact transpose action for future energy
  gradients and residuals while keeping MPI reverse-scatter ownership
  explicit. A public matrix-free quadratic cell-gradient energy now derives
  its residual and tangent from that same cached operator, with scalar/vector
  finite-difference, symmetry, semidefiniteness, nullspace and two-rank tests.
  Owned-cell DG0 integration weights provide physical measures without
  double-counting ghost cells.
- Add objective neighbour-reconstructed in-plane/normal fibre curvature on a
  2D parameter mesh, including rank/conditioning provenance and a smooth-field
  sequence with near-second-order error reduction; shell equilibrium remains
  unavailable pending virtual-work and patch-test gates.
- Add exact first- and second-variation actions for a two-channel neighbour-reconstructed
  bending energy for an independent fibre-direction field with fixed surface
  tangents. The operator is pointwise scale invariant, objective under a
  three-dimensional rigid rotation, and explicit about ghost residual
  assembly; its matrix-free tangent matches residual differences and Hessian
  symmetry, while complete shell coupling remains gated.
- Add DG0 scalar/vector cell-residual assembly with explicit cell-to-block-dof
  identity and MPI reverse/forward ghost scatter. The two-rank fibrous-bending
  test now closes the global energy-directional-derivative identity against an
  assembled PETSc residual vector.
- Add a reusable FEM-to-DG0 cell-average gradient transfer with an exact
  mass-inverse-weighted transpose. Scalar and three-component affine fields
  are exact, and rank-dependent ghost duals satisfy the global two-rank
  forward/adjoint work identity back to source FEM dofs.
- Add displacement-derived cell-fibre kinematics on a two-dimensional
  parameter mesh: reference tangent coordinates produce current 3x2 tangents,
  stretch and unit direction from a three-component FEM displacement. Exact
  directional derivative and adjoint actions reproduce rigid rotation and
  close global work in serial and under two MPI ranks.
- Close the corresponding displacement-level first variation of the
  neighbour-reconstructed fibre-bending energy. The bending response now
  exposes its exact direct surface-tangent dual; composing that dual and the
  direction residual with the convected-fibre adjoint matches finite-
  difference energy changes in serial and across a two-rank partition.
- Add exact directional linearization of the convected-fibre adjoint and of
  both bending-response dual paths. Their composition supplies a matrix-free
  displacement-level consistent tangent; residual differences agree in
  serial and across a two-rank partition. An independent PyTorch autograd
  audit used during development agreed at floating-point precision without
  becoming a runtime dependency. The public
  `operators.displacement_fiber_bending(...)` composition presents the result
  as one `energy / residual / tangent_action` contract. The composed residual
  and tangent are covariant under a superposed three-dimensional rigid
  rotation and the displacement Hessian action is symmetric.
- Define the runtime-checkable `NonlinearOperatorContribution` protocol for
  exact additive energy/residual/tangent contributions. It is the narrow
  Operator boundary for a future hybrid assembled/matrix-free Procedure, not
  a second solver or a shell-specific workflow.
- Add the internal hybrid-Newton promotion runtime: PETSc applies the assembled
  local Jacobian plus exact matrix-free contributions as the true operator and
  uses a separately owned assembled preconditioner. It defaults to the local
  Jacobian, but may be an independent approximation when stiffness exists only
  in a nonlocal contribution; the true operator is unchanged. Strong
  constraints are projected once at the composition boundary. A constrained
  displacement/fibre-bending solve converges in serial and gives the same
  displacement, bending energy, maximum response, retained reaction, free-
  residual norm, and Newton count with two MPI ranks. Failed attempts restore
  the pre-attempt field rather than exposing a rejected iterate as accepted
  state. An internal attempt-solver seam now lets this hybrid Newton runtime
  reuse the ordinary nonlinear Procedure's fixed/automatic load increments,
  cutback, progress events, snapshots, and `SimulationResult` evidence instead
  of introducing a second shell-specific load controller. The runtime also
  records the final Krylov reason, iterations, residual norm, and nonlinear-
  attempt linear-iteration total, so a failed experiment distinguishes
  nonlinear failure from a deficient linear preconditioner.
- Add a provider-neutral rotation-free edge contract that keeps the two work-
  conjugate pairs visible: displacement/effective boundary force and boundary
  normal rotation/bending moment. It classifies clamped, simply supported,
  guided, and free semantics while explicitly withholding executable lowering
  until a shell provider verifies its derived rotation and higher-order edge
  terms.
- Make neighbour-energy partition completeness explicit. One-ring stencils
  backed by shared-facet ghosts are accepted under MPI; wider stencils without
  an expanded halo are rejected before an energy or bending operator can
  produce partition-dependent scientific results.
- Add `FieldCaseData`, `FieldDatasetAssembler`, and
  `CampaignReport.require_field_dataset(...)` so accepted Campaign cases can
  become fingerprinted complete-field datasets without project-specific
  result-folder loops or bypassing quality gates.
- Add `agentfem support`, a consent-first community invitation that performs no
  account action, checks an existing GitHub login only when explicitly asked,
  and remembers support locally without storing identity or credentials.
- Add inspect-before-convert mesh compatibility through
  `agentfem inspect-mesh` and `agentfem capabilities meshes`. The public matrix
  separates neutral connectivity from solver formulation, fails closed on
  unknown cells, and identifies high-order tensor, prism, and pyramid routes
  as conditional until their acceptance corpora are complete.
- Extend mesh-quality evidence from triangle/tetrahedron mean ratio to sampled
  coordinate-map scaled Jacobians for quadrilateral, hexahedron, prism, and
  pyramid cells. High-order simplex geometry now also receives sampled map-
  validity checks.

### Changed

- Cache each quadrature field's distributed cell-point/dof permutation and
  use vectorized gather/scatter for constitutive state. This preserves the
  DOLFINx dofmap and MPI ghost semantics while removing repeated Python
  cell-point loops from nonlinear material updates and energy histories.
- Accelerate homogeneous Chaboche return mapping with an analytically
  differentiated Newton step protected by the existing root bracket. Invalid
  or out-of-bracket candidates fall back to bisection, and the local root is
  tightened before its consistent tangent enters global Newton.
- Reuse the constitutive state and assembled residual already accepted by J2
  backtracking line search in the next Newton iteration, instead of evaluating
  the identical trial point twice. Convergence tests and residual history are
  unchanged.
- Make the founding technical report the stable preferred citation while
  retaining the exact software release separately for reproducibility.
- Build the large macOS and Windows/WSL Complete Runtimes only after an
  explicit milestone dispatch instead of attaching gigabyte-scale artifacts
  to every Python package release.

### Fixed

- Make the exported WSL root filesystem own `gcc` and `g++`, expose the JIT
  toolchain in `agentfem doctor`, and accept the exported `.wsl` image in a
  clean environment so Docker-only environment variables cannot hide a broken
  first solve.

## [0.3.6] - 2026-09-14

### Changed

- Let people and AI agents explicitly request the single verified mirror
  channel without inferring location from an IP address or VPN.
- Make the Windows Complete Runtime installer prepare or update WSL through
  Microsoft's no-distribution route, with direct-web and Store source choices,
  restart-safe continuation, and an official offline-MSI path.

### Fixed

- Prevent the shortest Windows installation path from downloading an
  unnecessary Ubuntu distribution before importing the bundled AgentFEM
  runtime.
- Fail early with distinct diagnostics for unsupported Windows architecture,
  obsolete Windows/WSL, and a required restart instead of reporting a generic
  import failure.

## [0.3.5] - 2026-09-14

### Added

- Add an experimental finite-kinematics woven-membrane provider through
  `studies.static_membrane()` and the standard `model.step(...)` lifecycle.
  Independent tabulated warp/weft tension and trellising shear determine the
  residual and Jacobian from one stored-energy definition; accepted increments
  report deformation-Jacobian and membrane-energy checks.
- Add provider-neutral finite-rotation director-surface kinematics with
  objective membrane, transverse-shear, and curvature measures as the tested
  geometry boundary for a future fibrous-shell element.

### Changed

- Reject nonzero fabric bending stiffness in the in-plane membrane provider
  instead of silently discarding it. Shell bending, locking control, tool
  contact, friction, and inter-ply slip remain explicit promotion gates.
- Establish executable ownership boundaries for Model, Constitutive, State,
  Operator, Procedure, Backend, and Result/Verification. Built-in provider
  selection, scientific-family builders, nonlinear/transient evolution,
  operator lowering, model inspection, and result assembly now have separate
  internal owners without adding a second public workflow.
- Lower configured engineering Steps through a shallow immutable Model view.
  The source Model's load and constraint registries remain stable while the
  executable retains the exact active configuration used for its result.
- Scale hosted validation to the evidence affected by a change: targeted
  checks remain the development loop, while complete numerical, MPI, platform,
  installer, and scientific gates protect coherent pushes and releases.

### Fixed

- Keep compatibility Problem and Step types discoverable in generated API
  documentation after their implementations move to their owning modules.
- Bind source promotion audits to the current checkout instead of silently
  importing an older AgentFEM wheel from the invoking environment.
- Make the long nonlinear heartbeat concise and bounded so progress remains
  visible without accumulating unbounded terminal or in-memory history.

## [0.3.4] - 2026-09-11

### Added

- Add experimental mixed finite-strain J2 routes under exact affine-periodic
  kinematics: three-dimensional P2/DG0 and two-dimensional plane-strain
  Q2/DPC1, where DPC1 supplies the three pressure modes required by the 9/3
  formulation. The monolithic Newton system assembles all four
  `Kuu/Kup/Kpu/Kpp` blocks, preserves the existing multiplicative isochoric J2
  state transaction, and reports the independent primary field as
  `MEAN_KIRCHHOFF_STRESS` with tension-positive sign convention.
- Add mixed-state checkpoint ownership without exposing backend mixed-vector
  layout in the portable archive. The state transaction splits live and
  accepted mixed states into standalone displacement and mean-Kirchhoff-stress
  fields, then validates and reassembles them on restore.
- Extend portable field identity to discontinuous cell-interior moments. DPC
  coefficients are keyed by original physical cell and local mode, guarded by
  reference-cell layout identity, with 2-to-1 and 1-to-2 MPI-rank checkpoint
  acceptance coverage. Shared facet/edge moments fail closed.
- Add the exact two-dimensional Zhang--Feng--Khandelwal periodic-composite
  geometry and a public Q2/DPC1 diagnostic driver. The Table 5 assessor keeps
  every convergence and effective-tangent gate closed until content-bound
  evidence exists.
- Add an MPI-safe mixed-J2 energy audit that reports the primal Hencky energy,
  condensed mixed representation, signed gap, pressure orthogonality and
  nonnegative pressure-constraint defect as distinct scientific channels.
- Add a provider-owned affine macro-gradient lift and serial homogenized
  current-state algorithmic-tangent recovery. The recovery condenses the
  converged full Jacobian, records every PETSc column solve and equilibrium
  sensitivity, binds the constraint and accepted increment, and passes
  analytical two- and three-dimensional Hencky-elastic checks.
- Add structured harmonic region-average and point-probe responses. Local
  finite-element evaluation now finishes on every rank before AgentFEM owns
  the MPI reduction or deterministic point-owner selection.
- Recover the exact rectangular-MPC multiplier from the owned slave residual
  and expose the corresponding physical nodal reaction, global resultant,
  constraint gap and virtual-work evidence in serial and across two ranks.
- Add conservative elastic foundations with scalar isotropic, scalar normal
  and symmetric positive-semidefinite matrix stiffness. Provider-owned nodal
  reactions, resultants and stored energy now enter the common balance ledger.
- Publish provider-owned reaction fields through the same compact XDMF/HDF5
  dataset as ordinary results, including three-component ParaView-compatible
  output for two-dimensional vector fields.
- Add a content-bound fixed-mesh 2/4/8-increment certificate for the
  finite-strain multi-void J2 RVE and an opt-in installed-wheel CI route for
  the long scientific path.

### Changed

- Separate structural modal ownership without changing the public workflow:
  `mechanics` now selects physical modes, the FEniCSx/SLEPc backend owns
  distributed reduction and deterministic resource teardown, and `results`
  publishes modal fields and evidence. The compatibility entry point in
  `problems` remains available.
- Establish one internal `PreparedSolve` lifetime contract for reusable
  numerical allocations. Ordinary linear, exact-MPC, and harmonic prepared
  solves expose terminal, idempotent close semantics while retaining summaries
  and public solution fields after backend resources are released.
- Separate the mixed J2 condensed energy representation from its saddle
  variational density. `ELENER` uses \(p^2/(2\kappa)\), which is pointwise
  equal to the primal volumetric energy only when \(p=\kappa\ln J\);
  `MIXED_POTENTIAL` retains the pressure functional without presenting it as
  pointwise stored energy.
- Tighten the Zhang--Feng--Khandelwal Table 5 comparison contract with explicit
  load-increment/path convergence and componentwise first-Piola checks in
  addition to its vector, energy, tangent, cell-replication, MPI, restart, and
  discretization gates.
- Let periodic-cell history consume a two-dimensional macroscopic deformation
  gradient only when a plane-strain provider owns embedded 3D quadrature
  tensors. The recorder stores one common 3D tensor convention with
  `F33 = 1`; unrelated 2D constitutive paths continue to fail closed.
- Reuse the accepted finite-strain J2 material response as the baseline of its
  numerical algorithmic tangent, removing one redundant constitutive
  integration per point without changing the response or derivative.
- Restrict the long Zhang diagnostic drivers to final-state spatial output;
  accepted scalar and homogenized histories remain available without writing
  one full field dataset per load increment.
- Share one monotonic-target advance controller across nonlinear procedures.
  It owns accepted targets, bounded cutback, rollback and structured progress
  without moving constitutive or fracture state into the controller.
- Make modal and direct-harmonic publication bind the operators, live
  coefficients, mesh and constrained DOFs actually solved. Linear modal
  extraction rejects nonhomogeneous, time-dependent and remote prescribed
  motion. Direct harmonic response likewise accepts only stationary,
  homogeneous strong Dirichlet supports; moving, remote, MPC and weak
  kinematics fail before backend preparation. Harmonic loss operators reject
  zero frequency at every point and in either sweep order. Modal convergence now includes finite eigenpair
  residuals while repeated-mode cluster completeness remains separate
  comparison-applicability evidence. Rank-local identity, boundary-reduction,
  homogeneity, eigenvalue-candidate, residual, response-callback and publication
  failures are synchronized before the next collective so one bad rank cannot
  strand its peers. Modal results bind the accepted solve request as well as the
  operator identity, so changing the mode count, target or tolerances after a
  solve cannot relabel old eigenpairs. Executable mesh and DOF identities now
  use lossless IEEE-754 coordinate keys; translation and mechanically material
  small changes at large coordinate offsets cannot collide through tolerance
  quantization. Published modal and direct-harmonic results retain independent
  field and scientific-identity snapshots rather than aliases to a reusable
  Step. Complete MPI `SimulationResult` records must agree across ranks before
  rank zero's canonical manifest can be retained or written. Harmonic sweeps
  freeze the complete request before accepting their first point and publish
  the frequency axis reconstructed from accepted records, preventing mutable
  frequency, response, procedure or scientific-asset definitions from
  relabelling older evidence.

### Boundaries

- The first mixed finite-strain J2 lowerings are serial and limited to one
  exact affine-periodic constraint, with P2/DG0 in 3D or plane-strain Q2/DPC1
  in 2D. Distributed block-aware MPC, ordinary strong-boundary mixed lowering,
  and natural/body-load power are not yet supported. A temporary implementation
  bulk-to-shear ratio ceiling of \(10^4\) protects the numerical tangent until
  a direct analytical deviatoric tangent replaces subtractive extraction.
- Homogenized algorithmic-tangent recovery currently requires a completed
  exact-affine path whose provider declares purely kinematic macroscopic-
  gradient dependence. A checkpoint that reconstructs quadrature response
  without persisting the accepted-increment macro tangent fails closed rather
  than relabelling a zero-increment relinearization.
- The thin-3D tetrahedral P2/DG0 Zhang fixture is an experimental mixed
  diagnostic intended to mitigate volumetric locking, not the publication's
  two-dimensional quadrilateral Q2/DPC1
  three-pressure-mode 9/3 element. Table 5 remains unpromoted until the
  declared path, effective-tangent, replication, MPI/restart, and
  external-evidence gates pass.
- General contact still has no universal provider dual. Exact MPC and elastic
  foundation balance evidence applies only to their declared formulations;
  unsupported weak or contact reactions continue to fail closed.
- The fixed-mesh RVE load-path certificate is numerical path-stability
  evidence for its declared mesh and load, not an external validation of an
  arbitrary porous microstructure or a mesh-convergence claim.

## [0.3.3] - 2026-09-10

### Added

- Add a provider-neutral direct harmonic system over inspectable `K`, `M`, `C`,
  `K_loss`, and `F` operators. One prepared real-block problem now supports
  canonical frequency sweeps, named complex responses, forward/reverse
  execution and common `SimulationResult` histories without retaining every
  frequency field.
- Add atomic scalar-ledger checkpoint/restart for direct harmonic sweeps. The
  ledger binds the model assets, operator system, solver, response definitions,
  frequency axis and portable field identity; it can resume across execution
  order and MPI partitions while explicitly recording that full fields are not
  stored. Bounded progress events, status files and checkpoint retention use
  the shared execution lifecycle.
- Add reusable L2 projection preparation for repeated recovery of a live field.
  The projection space, mass matrix and KSP are assembled once while only the
  right-hand side changes, reducing Test 5H serial runtime and making long
  transient or frequency-domain recovery a first-class result operation.
- Add an automated external single-mesh comparison with NAFEMS R0016 Test 5H.
  The public 50-point forced-vibration sweep checks peak frequency, midspan
  displacement and explicitly recovered longitudinal stress, while independent
  residual, energy and loaded-area evidence and a machine-readable benchmark
  card retain the source, discretization and extraction boundary. The 1%, 2%
  and 3% acceptance limits are identified as AgentFEM gates rather than NAFEMS
  tolerances.
- Add a separate three-level Test 5H spatial-refinement stability certificate.
  The nonuniform complete-Q2 sequence requires decreasing successive changes
  and less than 1% change in the final pair for peak frequency, displacement
  and declared recovered stress. It deliberately reports neither observed
  order nor a continuum-error estimate, and does not relabel the nonmonotonic
  external-reference errors as convergence toward the published values.
- Add installed-wheel acceptance for the complete 50-point Test 5H sweep in
  serial and on two MPI ranks, plus scalar-ledger checkpoint transfers from
  one to two ranks and from two to one rank. Checkpoints bind executable
  operator, constraint, response, solver and software identity; they preserve
  accepted scalar evidence and explicitly do not restore finite-element fields.

### Changed

- Direct harmonic systems may select either nested field-split iteration or a
  monolithic direct/iterative policy. Evidence names the layout and PETSc matrix
  type; SPD-only Cholesky, ICC and CG policies are rejected because the dynamic
  real-block operator is not generally positive definite or symmetric.
- Prepared harmonic problems now freeze their actual lowering contract. Changes
  to operators, live coefficients, constraints, load phase, solution identity,
  material configuration or solver policy fail closed instead of mixing a
  cached matrix with new result metadata. NaN/Inf in the solution, residual or
  energy ledger is likewise rejected before evidence is published.
- The sweep maximum-displacement statistic now evaluates the exact maximum
  vector norm over one physical cycle. It no longer overestimates circular or
  otherwise non-proportional component motion by using the complex coefficient
  norm.
- Reusable harmonic and exact-MPC problems now expose one deterministic,
  idempotent resource lifecycle. Distributed PETSc allocations are released
  collectively by their owner instead of later through rank-local Python
  cyclic garbage collection; frozen results, summaries, public fields and
  provider-owned MPC graphs remain readable after close.

### Boundaries

- The provider-neutral small-strain structural direct-harmonic workflow is
  engineering maturity for the declared linear `K/M/C/K_loss/F` formulation,
  supported strong constraints and bounded frequency sweeps.
- Generalized-Maxwell harmonic response remains experimental. Test 5H exercises
  an elastic Rayleigh-damped structural system; it is not external validation of
  the generalized-Maxwell constitutive spectrum.
- Test 5H is an external numerical comparison, not experimental validation.
  Its acceptance limits are AgentFEM release gates, not NAFEMS tolerances, and
  its three-level evidence is observable stability rather than a GCI or
  continuum-error certificate.
- Complex modes, prestressed small-on-large response and nonlinear harmonic
  balance remain outside this release.

## [0.3.2] - 2026-09-09

### Added

- Add a public structural modal Study and SLEPc-backed generalized Hermitian
  Step. Strongly constrained degrees of freedom are removed before the solve;
  natural frequencies, residual evidence, and mass-normalized mode fields use
  the common `SimulationResult` lifecycle in serial and MPI.
- Add solver-independent FFT, FRF, free-decay damping, and modal-superposition
  tools that consume arrays or structured histories without embedding a
  beam-specific workflow.
- Add standard-linear-solid and generalized-Maxwell/Prony material-point
  spectra with exact state updates and dissipation, WLF/Arrhenius shifts, and
  a transparent fixed-spectrum fit. A restartable material-history procedure
  now returns accepted stress/internal-state histories and an independently
  integrated work--stored-energy--dissipation ledger through `SimulationResult`.
- Add a three-dimensional quasi-static generalized-Maxwell finite-element Step
  with committed quadrature state, regional materials, temperature shift,
  standard fields and work--storage--dissipation evidence. Prescribed uniform
  and nonuniform clocks are joined by error-controlled physical-time
  incrementation: one full step is checked against two half steps, rejected
  attempts roll back nodal and quadrature state atomically, and serial restart
  preserves the accepted path and next proposal. The adaptive decision is
  collective under MPI, and portable checkpoints are verified across one- and
  two-rank partitions; arbitrary production-scale repartition remains outside
  the release claim.
- Add a direct three-dimensional generalized-Maxwell harmonic Step. It lowers
  complex bulk/shear spectra and optional inertia to an exact real PETSc block
  system, publishes real/imaginary/amplitude/phase fields, and records stored,
  kinetic, dissipated and externally supplied cycle-energy evidence. A
  two-rank regression now verifies rank-identical phasors and energy evidence
  plus collective XDMF/ParaView output carrying all four fields. Successful
  solves also verify the unpreconditioned assembled global and per-block
  `A*x-b` residual instead of trusting only the KSP-reported norm.
- Add `ScientificFieldDataset`, a portable multi-field collection for neural
  operators and other field-learning workflows. It preserves channel-first
  shapes, units, geometry policies, masks, parameters, case evidence,
  deterministic train/validation/test splits, lossless NPZ storage and a
  content fingerprint without adding a machine-learning dependency to core.
- Tighten `FieldEncoding` and `NeuralOperatorSpec` validation, including
  normalized FNO/TFNO names, unique field and parameter identities, explicit
  boundary encoding and structured-grid compatibility.
- Add a versioned 0.3.2 release contract and fail packaging tests when commits
  beyond a published tag continue to report that tag's stable version.
- Add a machine-readable multi-source runtime distribution contract and an
  optional S3-compatible mainland China publication path. GitHub remains the
  canonical release identity; every regional download must preserve the exact
  accepted filename, byte count and SHA-256.
- Add a distinct assembled DCB finite-element benchmark provider using Q1 bulk
  elasticity, a paired zero-thickness interface and mesh-aligned precracks.
  It produces structural compliance/G evidence without relabelling the
  existing analytical beam oracle; ENF/MMB execution and convergence remain
  explicit promotion gates.
- Add a scoped DCB compliance convergence study and certificate. It requires
  three or more assembled mesh levels, decreasing reference and inter-level
  errors, bounded equilibrium residuals and stable evidence identities, while
  explicitly excluding cohesive evolution and crack-propagation validation.
- Add a distinct irreversible DCB propagation route with converged-state
  commit/rollback, automatic displacement-increment cutback, reaction and
  crack-front histories, and a bulk/cohesive/work energy ledger. A three-level
  nondimensional assembled regression now exercises the propagation
  certificate; source-identified DCB/ENF/MMB curves remain separate external
  promotion gates.
- Add a separate assembled ENF provider with three-point-bending supports,
  displacement control, a full vector cohesive tie, aligned precracks,
  reaction-derived compliance and pure Mode-II energy-release output. Its
  three-level certificate reaches the declared beam oracle without implying
  Mode-II propagation or external material-curve validation.

- Add committed finite-strain J2 `PDENER` state, quadrature output, volume
  quantity and homogenized history. The rate-independent linear-hardening law
  now separates recoverable `ELENER + HARDENER` from irrecoverable initial-
  yield work across trial, commit, rollback and restart.
- Add a solver-independent three-or-more-level DCB/ENF/MMB convergence
  certificate that checks reference error, last-refinement change, mode
  partition, cohesive-zone resolution and artificial dissipation. Malformed
  or internally inconsistent energy-release curves now fail before scoring.
- Add provider-owned MPC/weak/contact dual evidence with actual generalized
  force, accepted coordinate and physical resultant values. Static force and
  work ledgers now consume these values and remain unavailable when any channel
  is partial, duplicate or unmatched.
- Make exact affine periodic constraints the first native dual provider. The
  macro reaction comes from full-residual virtual work, accepted path work is
  checkpoint-safe, and periodic J2 tests independently match both
  \(V\mathbf{P}:\mathrm d\mathbf{F}/\mathrm d\lambda\) and Hill--Mandel work.
  Non-proportional path kinks retain distinct incoming and outgoing duals.
- Add MPI-aware construction diagnostics to exact rectangular periodic MPCs.
  Reports distinguish owned from ghost slaves and reject missing, multiply
  matched, or non-unit periodic relations before solve, while continuing to
  mark reaction distributions and macroscopic work unavailable until a real
  provider dual and work coordinate exist.
- Add a reusable prepared exact-MPC linear solve lifecycle with ordinary
  `LinearSolverOptions`, convergence evidence, safe augmented-to-public field
  transfer, and serial/MPI behavior. The periodic PDE benchmark now consumes
  this shared solver boundary instead of maintaining private lowering code.
  Evidence distinguishes reused compilation, allocation, and KSP state from
  matrix values that the current upstream backend still reassembles per solve.
  A distributed preflight also rejects Dirichlet conditions that were added
  after MPC slave selection and overlap owned slave DOFs.
- Lower one public `RectangularPeriodicMPC` directly through ordinary linear
  static, steady-heat, and constant-property transient-heat `model.step(...)`
  workflows. Strong Dirichlet data
  and exact elimination now follow separate assembly contracts; multiple or
  unknown providers fail before assembly, and reaction/work evidence remains
  unavailable until the active MPC provider supplies a physical dual. Linear
  transient runs prepare the operator lifecycle once per run instead of
  rebuilding it at every accepted time increment.
- Move the shared generalized work and cyclic energy ledger out of the fatigue
  domain module into the Result/Verification ownership layer while preserving
  the existing public compatibility imports.
- Add one runtime-independent `agentfem workspace` custody contract for the
  Complete WSL2 Runtime and ordinary Mamba installations, including verified
  migration to durable Windows storage and machine-readable safety status.
- Add a fail-closed Windows runtime remover that protects the project
  workspace and exports a complete recovery snapshot before unregistering the
  AgentFEM distribution.
- Add the NAFEMS LE10 curved three-dimensional elasticity benchmark with
  external stress evidence, mesh convergence and serial/two-rank equivalence.
- Add density-aware gravity and reference body-force lowering to ordinary and
  migrated Abaqus workflows, including the corresponding reaction and energy
  accounting paths.

### Changed

- Harden structural modal analysis with exact integer validation, deterministic
  serial/MPI mode orientation, operator-symmetry preflight, mass-orthogonality
  and stiffness-diagonalization evidence, and physically neutral mode-shape
  output semantics. Repeated eigenvalues now carry explicit cluster membership
  and invariant-subspace comparison, while incomplete truncations are marked
  rather than assigned false mode identity. A three-mesh slender-cantilever
  sequence adds analytical and discretization-convergence evidence. Complete
  user-supplied `K/M` systems remain a valid material-free expert path.
- Reject non-finite generic and generalized-Maxwell state at snapshot,
  restore, trial and commit boundaries; use cancellation-safe exact branch
  updates for very small increments and fail closed on singular spectral
  requests.
- Pin the documented conda installation route to the release-tested Python
  3.11 and DOLFINx 0.11 stack, publish a no-global-configuration TUNA mirror
  route for mainland China, and expose both commands to AI agents through the
  machine-readable documentation manifest.
- Keep Windows projects, results, and checkpoints in
  `Documents\AgentFEMProjects` by default while preserving the familiar
  `~/AgentFEMProjects` path inside WSL.
- Attach resolved project and output storage custody to project summaries and
  execution evidence, warning when a path remains owned by a replaceable WSL
  distribution.
- Make run directories and CLI summaries readable to people while retaining
  stable machine identities, latest-run lookup and structured JSON for agents.
- Add transactional replacement upgrades for the Complete Windows Runtime and
  independent global/China reliability routing under the same privacy schema.

### Boundaries

- Generalized-Maxwell harmonic analysis remains experimental until an
  independent structural frequency-response benchmark and robust
  near-resonance solver evidence are complete.
- DCB/ENF evidence verifies the declared assembled compliance and propagation
  workflows; it does not claim arbitrary delamination paths, general contact,
  or universal cohesive parameters.
- Windows remains supported through the WSL2 Complete Runtime Preview rather
  than a native PETSc solver stack.

## [0.3.1] - 2026-08-31

### Added

- Add a default-on, strictly whitelisted anonymous reliability channel with a
  bounded offline queue, coarse success sampling, message-free failure
  fingerprints, and a permanent `agentfem telemetry off` control.
- Add local diagnosis, private Codex/AI support tasks, sanitized feedback
  archives, repeated-failure escalation, and explicit authenticated GitHub
  issue submission without placing scientific models or results on the basic
  reporting path.
- Add an aggregate-only reference collector that rejects undeclared fields and
  retains no raw event, user identity, source IP, exception text, or scientific
  data.
- Add automated Complete Runtime Preview assembly for Windows through WSL2 and
  Apple Silicon macOS, including Gmsh redistribution evidence and installed
  runtime acceptance.
- Deploy the project-owned aggregate-only reliability collector and publish
  its reviewed HTTPS endpoint with the package.

### Changed

- Publish one compact Windows offline ZIP rather than duplicating its large
  `.wsl` image as two GitHub assets.
- Keep macOS runtime artifacts explicitly named `unsigned-preview`; 0.3.1 does
  not require an Apple Developer account or represent the package as Apple
  signed or notarized.

### Boundaries

- Online reliability delivery uses the project-owned Cloudflare endpoint. It
  remains fail-open, bounded, schema-whitelisted and permanently user-
  controllable with `agentfem telemetry off`.
- The Windows image is a public Preview until it passes acceptance on a real
  WSL2 host; container acceptance validates the embedded Linux runtime but
  does not impersonate Windows integration evidence.

## [0.3.0] - 2026-08-30

### Platform milestone

- Promote the public scientific language, provider-owned lowering, State and
  Result lifecycle, capability evidence, installed Linux/macOS routes,
  companion-provider seam, and fresh-agent workflow after all seven G1--G7
  gates passed against immutable package evidence.
- Establish `Study -> Model -> scientific assets -> model.step(...) ->
  SimulationResult` as the stable 0.3 public grammar while retaining reviewed
  0.2 compatibility delegates.
- Demonstrate that a genuinely fresh Codex session can install the candidate
  wheel, inspect its environment, construct and refine a plane-strain model,
  verify the structured result, and explain its scientific limits without
  project-specific history or human correction.

### Boundaries

- The 0.3 milestone stabilizes the scientific middle layer; it does not claim
  universal finite-element coverage, native Windows support, general contact,
  or universally validated nonlinear material and fracture formulations.

## [0.2.6 candidate] - 2026-08-30

### Added

- Add a machine-readable seven-boundary ownership contract covering Model,
  Constitutive, State, Operator, Procedure, Backend, and Result/Verification,
  together with dependency regression tests and an explicit restart/rollback
  State protocol.
- Add solver-neutral material-point schemas and validated user-material
  update contracts, preserving a path for reviewed external constitutive
  assets without moving executable foreign code into the engineering model.
- Add public finite-strain logarithmic J2 workflows for strong kinematics and
  affine-periodic RVE loading, including quadrature transactions, consistent
  tangents, cutback, MPI-portable restart, regional materials, void and
  multi-void realizations, non-proportional paths, and frozen Golden evidence.
- Add reviewed Abaqus migration and native-lowering gates that preserve the
  recursive source graph, Part/Instance scope, element identity, material and
  section assignments, and fail closed on unsupported semantics.
- Add framework-neutral neural-field contracts and the extension seam used by
  the separately installed AgentFEM-Learning provider.
- Add mixed-mode LEFM interaction-integral and DOLFINx field-extraction
  evidence with explicit path and equilibrium diagnostics.
- Add executable G1--G7 platform-promotion gates bound to exact source commits,
  wheel hashes, installed platforms, companion providers, and fresh-agent
  behavioral evidence.

### Changed

- Keep `Model` as the engineering facade while providers, builders, operators,
  State, the FEniCSx backend, and Result/Verification own their corresponding
  numerical and evidence responsibilities.
- Detect the MPI launcher family that matches the active `mpi4py` runtime
  instead of assuming the first system `mpirun` is compatible.
- Treat Linux and macOS installed-wheel evidence as the 0.3 platform gate;
  WSL2 remains the recommended Windows route and a separately tracked
  acceptance target.
- Publish the AgentFEM technical report as the project statement and durable
  software reference.

### Boundaries

- Finite-strain J2 remains experimental until an independent external
  structural benchmark passes; the current RVE evidence verifies the declared
  workflows rather than universal finite-strain plasticity.
- A fresh-agent trial and a companion-provider run remain independent evidence
  records; deterministic CI cannot impersonate either one.

## [0.2.5] - 2026-08-24

### Added

- Add one constraint-capability contract and preflight compatibility checks so
  unsupported analysis, procedure, or MPI combinations fail before assembly
  with stable diagnostics.
- Add a public rectangular `dolfinx_mpc` construction boundary shared by
  ordinary workflows and PDEAgent-Bench, plus periodic-pair diagnostics.
- Add installed-wheel platform-evidence aggregation and a separate fresh-agent
  trial recorder; deterministic CLI smoke evidence can no longer impersonate
  an unfamiliar AI agent.

### Changed

- Store two-dimensional displacement and other physical vectors as
  three-component visualization arrays on XYZ output geometry, with a zero
  out-of-plane component, explicit `U`/`Displacement` aliases, and warp
  metadata. The finite-element unknown remains two-dimensional.
- Preserve the one-grid XDMF/HDF5 result layout while making new 2D results
  directly usable by ParaView and PyVista Warp By Vector.
- Make `agentfem doctor` distinguish imported runtime version, installed
  distribution version, source shadowing, and MPI launcher mismatch.
- Record model-preflight failures, stable validation codes, stage and traceback
  in the common execution evidence instead of exposing backend attribute
  errors.

## [0.2.4] - 2026-08-24

### Added

- Add an experimental global Chaboche combined-hardening material with
  exponential isotropic saturation, multiple Armstrong--Frederick
  backstresses, backward-Euler quadrature integration, a fully discrete
  tangent, standard `ALPHA` output, cyclic amplitudes, rollback, cutback and
  restart through the ordinary `model.step(...)` workflow.
- Add source Study/procedure and accepted-time transfer metadata to
  `FieldHistory`, preserved through compact and MPI-portable archives.
- Add a layered sequential thermal/mechanical energy ledger that keeps heat
  balance and mechanical work residuals separate and explicitly refuses a
  monolithic conservation claim.
- Add engineering creep--fatigue V1 extraction from named scalar stress and
  temperature histories with declared dwell intervals, explicit reducers,
  user-owned rupture relations, retained sources, and addressable failure for
  missing or out-of-range evidence.
- Add formula-bearing scientific cards, official public model-definition
  references, focused material/global/restart tests, and a runnable 3D cyclic
  Chaboche example.

### Changed

- Preserve the released isotropic-J2 v4 serial checkpoint schema while using
  the extensible v6 schema for multi-backstress Chaboche state.
- Report Chaboche energy only as a state partition until dynamic-recovery
  dissipation and a structure-level cyclic energy benchmark close the full
  ledger.

## [0.2.3] - 2026-08-24

### Added

- Add an endpoint creep-rate time-integration error control for the global
  implicit creep Step. It remains independent of Newton convergence and the
  maximum accepted CEEQ increment, and rejected attempts restore displacement,
  quadrature state, stress, tangent, loading, and temperature atomically.
- Add a native small-strain axisymmetric solid formulation with shared
  `(r,z)` kinematics, full `(r,theta,z)` tensors, `2*pi*r` operator/load/result
  lowering, public total-force semantics, standard fields, linear elasticity,
  J2 plasticity, and implicit power-law creep. The NAFEMS R0027 Test 7 route
  now uses four Q2 radial cells and keeps radial, hoop, and axial stress errors
  below `0.03%`; the declared `0.5%` gate is an AgentFEM contract rather than
  an official NAFEMS tolerance.
- Add machine-readable lifecycle and replacement metadata for the Model
  vocabulary, expose it through Python and capability JSON, and report
  material/procedure-specific compatibility calls through `agentfem upgrade`
  without silently rewriting scientific Python.

- Add one immutable, inspectable Step execution-policy snapshot for declared
  solver, output, history, progress, and checkpoint controls; transient history
  requests may now be declared once on `model.step(...)` and are consumed by
  the common result lifecycle.
- Add one dependency-free product-language contract shared by package
  discovery, the Model facade, CLI capabilities, generated documentation,
  Agent Skill guidance, IDEs, and future GUI clients, with drift tests across
  every consumer.
- Freeze and index the current 558/645 PDEAgent-Bench snapshot with explicit
  micro/macro/minimum-family statistics, dimensional stratification, execution
  scope, upstream discussion, stronger manifest/report consistency checks, and
  repository-first evidence tools immune to an older installed wheel.

- Add a commit-pinned PDEAgent-Bench integration with a strict public-case
  schema, safe expression lowering, fourteen geometry specifications,
  Poisson/heat/linear-elasticity/Helmholtz/convection--diffusion/
  reaction--diffusion/wave solvers, strict grid sampling, and a failure-aware
  official-summary report.
- Add public scalar advection, SUPG, intrinsic-time-scale, and named reaction
  operators with formula-bearing knowledge assets and independent regression
  tests.
- Add accepted-physical-time `FieldHistory` capture for transient scalar
  fields, with explicit interpolation/range policy, compact persistence,
  scientific content identity, and coordinate-keyed portability across MPI
  partitions and rank counts.
- Let global Arrhenius creep consume a temperature history at attempted
  increment endpoints; cutback and restart restore the accepted temperature
  together with displacement and quadrature state.
- Add inspectable temperature-property tables and a temperature-dependent
  isotropic thermoelastic property record for sequential stiffness and thermal
  expansion.
- Add a three-dimensional heat-to-creep component contract in which accepted
  transient temperature states directly drive global Arrhenius creep on the
  same physical clock.
- Add conservative nonlinear transient heat transfer for tabulated
  conductivity and specific heat. The public `model.step(...)` route lowers
  automatically to a PETSc SNES solve using a sensible-enthalpy increment,
  with shared progress, heat ledger, rollback, checkpoint/restart, and MPI
  behavior.

### Changed

- Let global creep histories inherit the model's declared consistent time
  unit; an undeclared unit system no longer labels arbitrary model time as
  seconds.
- Print the scientific rejection reason when an automatic nonlinear increment
  is cut back.
- Move finite-strain and mixed hyperelasticity, explicit dynamics,
  finite-strain explicit dynamics, and implicit structural dynamics behind
  provider-owned scientific builders; their historical Model methods remain
  thin 0.2.x compatibility delegates.
- Separate the public direction roadmap from private release gates, technical
  debt, risks, benchmark tactics, and execution sequencing.

- Move linear-static/steady-conduction, J2, and implicit-creep scientific
  construction behind internal provider-owned builders; historical `Model`
  methods remain thin 0.2.x compatibility delegates.
- Make top-level workflow modules and heavy result-output modules lazy while
  preserving the public import surface, substantially reducing startup cost
  for CLI, agent, campaign-worker, and short scientific jobs.
- Lower case-varying known formulas to finite-element fields before assembly
  so repeated scientific inputs reuse compiled weak forms instead of invoking
  formula-specific C++ compilation.
- Record captured thermal histories in transient Step summaries and publish
  the heat-to-creep transfer contract through the manual, Agent Skill,
  roadmap, and scientific knowledge catalog.
- Reject silent history extrapolation and unsafe MPI NPZ history writes; field
  histories use the same physical-DOF identity as portable transient state.
- Keep linear and state-dependent heat steps on the same convection-ledger
  convention and reject ambiguous combinations of automatic tabulated
  properties with user-supplied `C` or `K` operators.

## [0.2.2] - 2026-08-19

### Added

- Add a framework-neutral neural-field executor boundary: user-owned PyTorch,
  JAX, DeepXDE, or laboratory solvers can consume
  `NeuralFieldExecutionRequest` through `model.step(..., executor=...)` and
  return the common `SimulationResult` without an official learning package.
- Add `agentfem.learning` as the public scientific-learning entry point while
  preserving `agentfem.surrogates` throughout the 0.2.x compatibility line.
- Add declarative neural-field contracts for residual, variational-energy,
  data, and constraint objectives; boundary/initial/interface conditions;
  sampling; neural representations; and inverse parameters. These contracts
  cover future PINN, VPINN, Deep-Ritz/DEM, XDEM, and related providers without
  claiming that those external trainers are bundled in the core package.

### Changed

- Clarify the open extension boundary: third-party learning engines belong in
  optional provider distributions, while confidential customer data,
  calibration assets, and domain products remain in independent private
  packages rather than private branches of the open core.
- Add a README-first agent route that lets a coding agent discover the
  environment, health check, project templates, execution lifecycle, and
  verification contract before a new user has to reproduce the manual setup.
- Establish AgentFEM-Learning as the optional official companion for maintained
  scientific-learning providers while keeping user-owned models directly
  executable through AgentFEM core.

## [0.2.1] - 2026-08-17

### Added

- Add progressive `core`, `advanced`, and `expert` public API discovery to
  Python, CLI capability JSON, and machine-readable documentation.
- Add model-owned execution context so every built-in provider can retain its
  target, material, model, and declared output product.
- Add inspectable Step option contracts with accepted/required keyword names
  to every built-in provider and expose them through capability JSON.
- Add progressive `core`, `advanced`, and `compatibility` discovery for the
  model-owned method vocabulary.
- Ship the AgentFEM coding-agent guidance as a standards-compatible,
  progressively disclosed Skill with versioned interface metadata.

### Changed

- Unify static, nonlinear, heat-transfer, Standard dynamics, Explicit
  dynamics, J2, and creep completion around `solve_result()` and
  `SimulationResult`.
- Allow output to be declared once through
  `model.step(..., output="results.xdmf").solve_result()` while preserving
  `solve_result(output=...)` and expert low-level routes.
- Let field constructors and models consume imported mesh facades directly;
  vector constraints also accept engineering axis names.
- Migrate installed templates and release-facing examples to the converged
  model-owned Step and result workflow.
- Reject misspelled or procedure-inappropriate `model.step(...)` options before
  form assembly, with stable issue codes and repair suggestions.
- Make bundled cases consistently use physical Study factories such as
  `static_solid`, `transient_heat_transfer`, and `dynamic_solid`.

### Fixed

- Make declarative output finalization idempotent during 0.2.x migration.
- Make the generated API reference consume progressive module declarations
  without importing the FEniCSx runtime.
- Make MathJax rendering deterministic across direct loads and MkDocs instant
  navigation without requiring a browser refresh; the pinned runtime and fonts
  are served with the manual rather than fetched from a third-party CDN.
- Preserve an explicitly selected Explicit/central-difference procedure during
  internal capability checks even when the Study prefers Newmark.

## [0.2.0] - 2026-08-13

AgentFEM 0.2.0 is the first non-prerelease distribution. Scientific maturity
remains capability-specific: experimental formulations are not promoted merely
because the package version is stable.

### Added

- Add a solver-integrated cyclic cohesive fatigue lifecycle with exact cycle
  coordinates, adaptive cycle blocks, rollback, restart and named interfaces.
- Add an explicit proportional mixed-mode cyclic law with complete local jump
  extrema, cohesive GI/GII energy ranges, BK/power interaction, material-aware
  fields and physical-facet restart across MPI rank counts.
- Add explicitly ordered closed non-proportional jump paths, segment-resolved
  mixed-mode fatigue driving, path evidence, global dispatch and atomic
  rollback/restart.
- Re-equilibrate and compare every degraded ordered-path station before a
  non-proportional cycle block can be committed.
- Add a transactional generalized work--energy ledger for natural loads,
  reference-point force/moment, prescribed motion, MPC/weak/contact channels
  and cycle-jump blocks.
- Add DCB/ENF analytical compliance and structural energy-release oracles plus
  an MMB contract with mandatory mode partition, process-zone resolution and
  numerical-dissipation guardrails.
- Track multiple cracks on one cohesive surface with persistent physical-facet
  identities and explicit birth, merge, split and death events.
- Fit Paris relations strictly as postprocessing evidence from accepted crack
  histories, without prescribing crack advance in the solver.
- Add MPI-portable quadrature state with stable physical identities for J2 and
  creep histories, including cross-rank restart tests and regional materials.
- Add a public thick-cylinder J2 benchmark based on an independently published
  elastoplastic structure, with analytical first-yield pressure and serial/MPI
  equivalence evidence.

### Changed

- Enable the public J2 global Newton route under MPI after the external
  thick-cylinder structure benchmark; global creep MPI remains experimental.
- Rework the README around the public value proposition, cross-platform
  installation, first runnable project, release examples, and extension path.
- Promote the package installation command from prerelease opt-in to ordinary
  `pip install agentfem` while retaining explicit maturity labels per workflow.

### Fixed

- Make quadrature ownership, ghost synchronization, transaction rollback, and
  checkpoint restore deterministic across MPI partition counts.
- Re-equilibrate every degraded station of an ordered mixed-mode fatigue path
  before accepting a cycle block.
- Align the package version, citation metadata, release contract, wheel payload
  checks, and documentation manifest for the immutable 0.2.0 artifacts.

## [0.2.0a2] - 2026-08-10

### Added

- Installed project templates for static solids, steady heat transfer, and
  structural dynamics, with one `check -> run -> inspect -> verify` lifecycle.
- Direct Abaqus C3D10H import and a P2 displacement/DG0 pressure mixed route
  for quasi-incompressible periodic hyperelastic cells.
- Engineering coordinates, mesh-set semantics, cohesive-interface lowering,
  portable cohesive state, and distributed interface assembly.
- Unified histories, field probes, path sampling, reactions, energy evidence,
  checkpoints, provenance seals, and result verification policies.
- Dynamic cohesive-fracture V0-V4 guardrails and Mooney-Rivlin finite-strain
  material support, both kept explicitly experimental where appropriate.
- Campaign-to-dataset-to-surrogate workflows with validation, applicability
  guards, PyTorch adapters, and FEM fallback.
- A scientific reference site, project upgrade preflight, capability reports,
  and machine-readable release scope.

### Changed

- Public examples consistently use `model.step(...)` and the shared
  `SimulationResult` lifecycle.
- Abaqus periodic-cell examples now preserve C3D10H formulation identity and
  express three-dimensional uniaxial-stress macro control directly.
- Release CI now builds distributions once, verifies the exact wheel to be
  uploaded, then publishes the same immutable artifacts. GitHub provenance
  attestation is added when repository visibility supports it.
- Installed-wheel smoke now compares the complete runtime payload and executes
  every bundled project template plus the release-facing workflow set.

### Fixed

- MPI result, checkpoint, and cohesive-state identity across partition counts.
- Documentation navigation, mathematical rendering, mobile layout, and
  scientific-reference organization.
- Stale same-version installations can no longer satisfy the release gate.

## [0.2.0a1] - 2026-08-03

- First public alpha preview of AgentFEM as an AI-native finite-element
  platform with readable study, model, step, result, campaign, and evidence
  contracts.

[Unreleased]: https://github.com/haoming-luo/agentfem/compare/v0.6.1...HEAD
[0.4.3]: https://github.com/haoming-luo/agentfem/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/haoming-luo/agentfem/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/haoming-luo/agentfem/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/haoming-luo/agentfem/compare/v0.3.8...v0.4.0
[0.3.8]: https://github.com/haoming-luo/agentfem/compare/v0.3.7...v0.3.8
[0.3.7]: https://github.com/haoming-luo/agentfem/compare/v0.3.6...v0.3.7
[0.3.6]: https://github.com/haoming-luo/agentfem/compare/v0.3.5...v0.3.6
[0.3.5]: https://github.com/haoming-luo/agentfem/compare/v0.3.4...v0.3.5
[0.3.4]: https://github.com/haoming-luo/agentfem/compare/v0.3.3...v0.3.4
[0.3.3]: https://github.com/haoming-luo/agentfem/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/haoming-luo/agentfem/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/haoming-luo/agentfem/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/haoming-luo/agentfem/compare/v0.2.6...v0.3.0
[0.2.6]: https://github.com/haoming-luo/agentfem/compare/v0.2.5...v0.2.6
[0.2.5]: https://github.com/haoming-luo/agentfem/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/haoming-luo/agentfem/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/haoming-luo/agentfem/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/haoming-luo/agentfem/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/haoming-luo/agentfem/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/haoming-luo/agentfem/compare/v0.2.0a2...v0.2.0
[0.2.0a2]: https://github.com/haoming-luo/agentfem/compare/v0.2.0a1...v0.2.0a2
[0.2.0a1]: https://github.com/haoming-luo/agentfem/releases/tag/v0.2.0a1
