# Cast3M case review · refactor decisions before migration

Baseline: [128 pinned entry points](../2026-12-29/api-map.json). The first
75 are the downloadable sources in site revision 02693e9b. The other 53
include independent checks, original controls and other owners' projects;
review them for transfer, do not rewrite the reference. A gallery card,
a script, a solver run and an independent check are different counts.

Route: **G** mesh and grading, **B** spatial boundary data, **N** nodal
and modal layouts, **Q** quadrature and tensor quantities, **H** accepted
history, **M** named measurements using existing capabilities. Routes
describe the review focus, not a requirement to add an interface. Preserve
the physical choices in the last column even if two projects look alike.
Common table and claim handling is reviewed separately across all routes.

## Editable downloads (75)

| Input | Area | Route | Visible assumption or independent check |
| --- | --- | --- | --- |
| Contact2D | contact | NQ | Keep plane stress, separate floor, normal force and both field norms. |
| Contact2Djeu | contact | NQ | Offset the analytical plane, retain free travel and effective penetration. |
| Contact2Djeufaible | contact | NQ | Keep mean edge gap distinct from pointwise enforcement and from discrete pairing. |
| Contact3D | contact | NQ | Explicit reference vs pushed-forward stress, signed gap and independent guard. |
| Contact3Djeu | contact | NQ | Keep offset, original z datum, penalty compliance and uncancelled force check. |
| joi22 | interface | NM | Independent traces, positive-side load split and fixed-side reaction. |
| joi44 | interface | NQ | Compare thermal traction before equilibrium for both cell and point temperatures. |
| joi45 | interface | NM | Preserve rotating orthotropic frame, loaded corner components and opposite force. |
| rupt1 | fracture | GQ | Grade about the axisymmetric crack tip; retain radial weighting and each contour. |
| rupt2 | fracture | GQ | Keep out-of-plane thermal work and individual ring checks distinct from the mean. |
| rupt3 | fracture | GQ | Preserve y-fast ordering, pressure sign and SIF conversion for each ring. |
| rupt5 | fracture | GQ | Preserve the physical pressure footprint as the crack grows, including lip work. |
| rupt6 | fracture | GM | Keep front weighting, independent opening estimates and measured denominator. |
| rupt7 | fracture | GQ | Keep signed mode I/II interaction values and J as a separate cross-check. |
| rupt8 | fracture | QM | Retain seven-ring global J and separate energy profiles, never count aliases. |
| dy_devo3 | dynamics | H | Read rotation by component, retain two contact signs, transition and torque balance. |
| dy_devo5 | dynamics | NH | Use existing modal load projection and two response stations across the zero. |
| dy_devo6 | dynamics | GH | Read permanent set directly and retain the shared station between phases. |
| dyna12 | dynamics | GH | Check probe clocks explicitly, retain free response and impulse-centroid balance. |
| dyna5 | dynamics | GN | Keep interface basis and truncation visible; reduced coordinates are not nodes. |
| dyna6 | dynamics | GN | Use exact nodal projection at the specified station, not nearest index. |
| dyna9 | dynamics | N | Separate rotations from displacement in all six modes; preserve shifted comparison. |
| dyna_nl1 | dynamics | GH | Separate preload from release clock and retain prescribed interpolation. |
| flam1 | dynamics | GN | Recover axial force per element before buckling; do not sample it as a node. |
| fsi4 | coupled | M | Keep Fourier order, two walls, spring attachments and fluid residual visible. |
| stru2 | elastic | M | Link probe coordinates with signed displacement targets and units. |
| stru4 | elastic | GM | Keep pressure-free elbow moments about A, global loads and equilibrium. |
| vibr2 | dynamics | N | Retain custom Q8 node pairing and cyclic constraint residual. |
| vibr6 | dynamics | GH | Preserve complex branches, rest normalization and divergence bracket. |
| vibr10 | dynamics | M | Preserve signed quadrature convention, impedance residual and orbit. |
| vibr13 | dynamics | GN | Compare two pipe theories with measured preload and axial modes included. |
| ther-perm | thermal | GM | Preserve graded spacing and tabulated conductivity; use physical coordinates. |
| ther1bis | thermal | GM | Preserve source cutoff, profile, temperature at C2 and independent power. |
| ther7or | thermal | QM | Separate volume, nodal and flux heat inputs and shell/solid sampling depths. |
| thme1 | thermal | H | Bind thermal and displacement histories to common times, retain interval means. |
| thpl1 | thermal | Q | Separate Gauss states from extrapolated corner and radial expansion checks. |
| elas1 | shell | GN | Explicit meridian, pressure orientation, axisymmetric line load and rim displacement. |
| elas2 | shell | N | Clamped edge, symmetry, pinching displacement and force-work balance. |
| elas3 | shell | N | Free short cylinder; do not inherit clamped edge from elas2. |
| elas4 | shell | NQ | Retain six load points and forces; explicitly average two incident stress traces. |
| elas7 | shell | M | Preserve three-way connectivity and choose outer fibre on named branch. |
| elas8 | elastic | GQ | Keep curved Q9, corner trace, mapped ellipse and difference from Q8. |
| elas11 | elastic | GQ | Preserve temperature order, axis constraints, hoop measure and direct corner trace. |
| elas13 | beam | GN | Keep nodal foundation end weights, independent free-body and support moments. |
| elas20 | beam | GN | Preserve elbow curvature, named transitions and fixed-end moment. |
| cube | materials | QH | Retain each accepted stress field and both original error denominators. |
| testICQ4 | elastic | Q | Preserve B-bar formulation and mean stress including the out-of-plane term. |
| orth6 | elastic | M | Mark supplemental station separately; retain four global stress traces. |
| comp1 | shell | M | Keep seam topology, material frames, pressure, work and radius probes. |
| comp2 | shell | M | Keep laminate order and free central transverse displacement under symmetry. |
| four1 | shell | GM | Separate prestress and follower stiffness; keep projected residual and conventions. |
| beton | materials | Q | Keep fixed crack normal and distinguish extrapolated tension from the point law. |
| endoaxi1 | materials | QH | Check all points below damage onset; inferred zero is not solved damage. |
| endoaxi2 | materials | QH | Retain tangent, temperature and travel checks at accepted substeps. |
| endoaxi3 | materials | QH | Preserve path changes, internal variables and separate reference stations. |
| endocp1 | materials | QH | Keep plane stress and short-path guard, do not infer damage evolution. |
| norton_cis1 | materials | QH | Preserve tensor vs engineering shear, 3D internal states and physical clock. |
| norton_tra1 | materials | QH | Retain force control, time hardening and all active comparisons. |
| ohno2 | materials | NQ | Keep independent local basis and no-flow guard on the short elastic path. |
| plas1 | materials | BQ | Apply only axial displacement varying over the end face, retain virtual work. |
| plas2 | materials | GM | Keep hollow sphere geometry and evaluate radial displacement at physical points. |
| plas4 | materials | BH | Retain imposed strain and analytical loading/unloading checks. |
| plas5 | materials | Q | Keep biaxial path and dual Drucker-Prager activation visible. |
| plas6 | materials | BQ | Keep each station and the normal plus shear work on the prescribed strip. |
| plas7 | materials | BQH | Preserve one free component, seven section moments and two recovered stresses. |
| plas8 | shell | H | Retain full DKT loading and reaction history, not only a terminal value. |
| plas9 | materials | QH | Preserve separate histories of two parallel materials through all increments. |
| plas10 | materials | QH | Maintain hydrostatic loading and sign convention for pressure and strain. |
| plas11 | materials | M | Keep generalized strain and curvature controls and independent plastic limit. |
| plas12 | materials | H | Keep explicit restore, restart comparison and integrated work check. |
| plas13 | beam | NH | Preserve positive path, hinge law and independent base moment. |
| pore1 | coupled | QH | Keep undrained condition, zero dilation and pressure sign convention. |
| preston1 | materials | M | Retain independent scalar root and the temperature and rate assumptions. |
| vsur1 | geometry | G | Connect the ten chords; a geometric identity is not a solution test. |
| zeril1 | materials | M | Keep independent consistency equation at zero constitutive rate. |

## Transfer and negative controls (53)

| Input | Area | Route | Visible assumption or independent check |
| --- | --- | --- | --- |
| NeoHookeen_Traction3D | materials | H | Full finite stretch, compare reaction and analytical homogeneous stress. |
| cea | beam | GH | Keep the alternative load history separate from the same-name archive. |
| chaboche2 | materials | H | Separate the two histories and do not transfer reference values between decks. |
| conduction | thermal | GM | Retain separate boundary flux, volume source and independently integrated power. |
| convective_plate | thermal | M | Retain convection signs and probe location. |
| ddi | materials | Q | Keep both flow mechanisms and original point identities. |
| dy_devo4 | dynamics | GN | Separate modal projection, stop location and impact response. |
| dy_devo8 | dynamics | M | Separate polygon contact from circular contact and both sign conventions. |
| dyna11 | dynamics | GH | Keep radial stations, rest state and pressure step. |
| dyna7 | dynamics | N | Preserve sloshing poles and residual check; track tiny frequencies separately. |
| dyna8 | dynamics | M | Retain all poles and band counts; do not fit a selected mode to a target. |
| dyna_nl3 | beam | GH | Retain follower load and release history, not the CEA alternative. |
| elas17 | beam | GM | Keep truss topology and member-local thermal eigenstrain. |
| elas18 | beam | GN | Recover beam tip in the stated frame, keep pure end load. |
| elas9 | elastic | NQ | Keep actual HEX20, direct and recovered stress separate. |
| elasp | elastic | N | Retain polygonal pressure geometry and distinguish it from curved LE1. |
| equ_chaleur2D | thermal | GM | Preserve Gmsh tags and distinguish boundary and interior probes. |
| equ_chaleur3Dtet | thermal | NM | Keep tetrahedral interior and boundary measurements distinct. |
| gap | coupled | GH | Keep thermal expansion, contact event and receiving-face switch explicit. |
| gdep5 | materials | QH | Preserve large rotations, residual force and formulation guard. |
| guionnet_tra | materials | Q | Preserve free thickness and embedded reference separately. |
| joi41 | interface | QM | Two blocks only, compare intact and discontinuous traces independently. |
| limitT3 | elastic | Q | Diagnostic compressibility sweep; never substitute it for the original patch. |
| mixed | elastic | NQ | Keep mixed field split, sign of pressure and stabilization visible. |
| mixed_heat | thermal | GM | Preserve quadratic transitions, power and actual interpolation. |
| ortho-cu20 | elastic | Q | Keep material direction relabeling, original pressure and HEX20. |
| ortho-vari-2D | elastic | Q | Preserve twelve angles, two affine strains and independent energy. |
| plas14 | materials | GN | Retain fibre law equilibrium and explicit root selection. |
| pore2 | coupled | GH | Keep undrained unloading separate from subsequent radial drainage. |
| pore3 | coupled | GH | Keep drained face and coupled pressure time series. |
| poudre1 | materials | QH | Preserve saturation, initial density and distinction from full deviatoric flow. |
| q4ri_bcn | elastic | Q | One point, reaction and kinematic checks; do not silently fully integrate. |
| q8ri_bcn | elastic | Q | Retain two-by-two integration with genuine Q8 interpolation. |
| reprise_1 | coupled | H | Keep split and continuous runs, compare physical state rather than run IDs. |
| rigi_ic_2d | elastic | M | Do not mix plane stress, plane strain and radial reaction measures. |
| rubber_paths | materials | H | Preserve stretches, shear, incompressibility choices and material parameters. |
| rupt4 | fracture | GQ | Retain traction work and pressure sign; no missing-lip shortcut. |
| rupt9 | fracture | GQ | Preserve imported outer mesh, signed interaction components and refinement study. |
| temperature_wave | thermal | H | Keep probe phase and constrained heat reaction on the same clock. |
| testICQ8 | elastic | Q | Distinguish projected dilatation from raw stress. |
| testICT3 | elastic | Q | Leave original limits and poor response visible; diagnostics cannot replace it. |
| testICT6 | elastic | Q | Preserve quadratic triangular interpolation and pressure sign. |
| test_pres_cham | elastic | BM | Compare spatial pressure representations by force and moment. |
| test_sif_2d | fracture | GQ | Retain independent crack opening and domain paths. |
| ther2 | thermal | M | Preserve three heat inputs as three runs of one entry point. |
| thermal_shock | thermal | GH | Retain initial condition and heat input sign for each station. |
| thme2 | coupled | H | Keep displacement-triggered thermal switch visible at accepted time. |
| timf1 | beam | GN | Keep six thicknesses and transverse shear comparison. |
| tran2 | thermal | H | Retain radial weighting, transient heat input and constrained flux. |
| tran8 | thermal | H | Retain bar temperature wave and insulation. |
| vibr3 | dynamics | N | Maintain tapered Q8 and consistent mass. |
| vibr4 | dynamics | N | Retain actual skew, rotation constraints and plate formulation. |
| vibr5 | dynamics | N | Distinguish axial rigid motion from flexible modes. |
