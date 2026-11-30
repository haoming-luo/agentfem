# High-temperature verification: sources and evidence

This is the navigation entry for high-temperature verification. It connects
external references, existing implementation and reproducible evidence without
duplicating the scientific reports. Inventory updated: 2026-11-30.

## Choose the right document

| Need | Start here |
| --- | --- |
| Development order and release gates | [0.5.1 plan](../release_051_verification_plan.md) |
| Equations, analytical checks and historical numerical results | [Creep/fatigue verification](../creep_fatigue_verification.md) |
| Public thermal and creep workflow | [Thermal stress and creep](../solution_procedures_and_thermal_creep.md) |
| Inputs for lifetime assessment | [Accepted material-point histories](../material_point_histories.md) |
| Strain-life calculation | [Strain-life assessment](../strain_life_assessment.md) |
| Experimental observations and censoring | [Specimen life observations](../life_observations.md) |
| P92 experimental prediction and remaining gaps | [P92 evidence map](../p92_validation.md) |
| External-source inventory and raw-data fingerprints | `evidence/creep/sources-051.json` in the source repository |

The source manifest uses repository-relative paths for implementation evidence
and explicitly marked workspace-relative paths for external originals. Large
original datasets remain in that local cache, not in the installed package.
Its absence on another computer is expected: obtain the named files from the
recorded URLs and verify their fingerprints before using them.

After obtaining the permitted originals, check their recorded local paths with:

```bash
python tools/check_external_source_cache.py --workspace /path/to/research-workspace
```

The tool needs only Python. It reports missing or changed files, identifies
dataset entries without a recorded local path, and makes no downloads. Its
exit code is nonzero if a declared local original is missing or mismatched.

## External source register

| ID | Source | Intended use | Current status |
| --- | --- | --- | --- |
| HT-01/02 | [Abaqus creep integration/relaxation verification](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEBMKRefMap/simabmk-c-creep.htm) | Constant-stress creep and fixed-strain relaxation; analytical and single-element checks | Independent Norton/sinh material-point, structural and installed examples pass; not an executed Abaqus comparison |
| HT-03 | [NAFEMS R0027 Test 7, Abaqus reproduction](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-creeptest7.htm) | Pressurized thick cylinder; radial stress profiles and steady solution | Installed project, full-integration spatial and transient refinement passed |
| HT-04 | [COMSOL primary creep under nonconstant load](https://doc.comsol.com/6.3/doc/com.comsol.help.models.nsm.variable_load_creep/variable_load_creep.html) | Physical clock under stepped uniaxial/biaxial stress | Eight material-point time-hardening checks pass; strain-hardening and structural reproduction remain separate |
| HT-05 | [COMSOL Lemaitre–Chaboche, application 41971](https://www.comsol.com/model/lemaitrechaboche-viscoplastic-model-41971) | Fixed-parameter cyclic constitutive verification | Original 6.3 page cached/hashed; unified-rate/softening/recovery differences audited, not executed |
| HT-06 | [COMSOL elastoplastic creep](https://www.comsol.com/model/download/1559961/models.nsm.elastoplastic_creep.pdf) | Combined plastic loading, holding and unloading | Original 6.3 page cached/hashed; generic activation verified; tabulated J2 now has independent local/structure checks (HT-14); target-table gap remains, full comparison not executed |
| HT-14 | [MOOSE isotropic radial return](https://mooseframework.inl.gov/moose/source/materials/IsotropicPlasticityStressUpdate.html) and [Abaqus table convention](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECAERefMap/simacae-t-prpmechanicalplasticplasticisotropic.htm) | Generic piecewise-linear isotropic hardening | Independent scalar roots, tangent differences, 3D uniaxial equilibrium, joint creep and cyclic restart checks; [frozen protocol](../internal/tabulated_j2_protocol_20261130.md) |
| HT-12 | [MOOSE power-law source](https://mooseframework.inl.gov/docs/doxygen/modules/PowerLawCreepStressUpdate_8C_source.html) | Distinguish shifted clock origin from activation | Official implementation read; direct archive request returned HTTP 403; no executed MOOSE comparison |
| HT-07 | [COMSOL thermally induced creep](https://doc.comsol.com/6.4/doc/com.comsol.help.models.nsm.thermally_induced_creep/thermally_induced_creep.html) | NAFEMS hollow-sphere prescribed-temperature benchmark | Five endpoints, radial/angular/time refinement and final-code confirmation passed; [protocol and scope](../internal/thermal_creep_protocol_20261129.md) |
| HT-09/10/11 | [COMSOL creep dissipation](https://doc.comsol.com/6.4/doc/com.comsol.help.sme/sme_ug_theory.06.039.html), [Abaqus coupled heating](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEANLRefMap/simaanl-c-couptempdisp.htm), [COMSOL adiabatic heating](https://doc.comsol.com/6.4/doc/com.comsol.help.sme/sme_ug_solid.07.103.html) | Physical dissipation, explicit conversion fraction and sensible heat | Original pages cached/hashed; bounded feedback checked against independent integral, ODE and Fourier references, not an executed commercial solver; [protocol](../internal/creep_heat_feedback_protocol_20261129.md) |
| INDEX | [ANSYS verification manual](https://ansyshelp.ansys.com/public/Views/Secured/corp/v252/en/ans_vm/Hlp_V_VMTOC.html) | Locate CR1 constant load, CR2 constant displacement, CR3 variable load, CR4 cylinder, CR6 thermal creep | Index only; not an executed ANSYS comparison |
| LIFE-01 | [MathWorks rainflow, R2026b](https://www.mathworks.com/help/signal/ref/rainflow.html) | Published nine-row count/range/mean table for nested reversals | Rechecked 2026-11-29; installed test passed; page cached and hashed outside repository |
| LIFE-02 | [COMSOL 6.4 cycle-counting benchmark](https://doc.comsol.com/6.4/doc/com.comsol.help.models.fatigue.cycle_counting_benchmark/cycle_counting_benchmark.html) | Rainflow and binned Miner usage | Seven cycle triples match; usage 0.1823939 versus published 0.182; two source-table inconsistencies recorded in protocol |
| LIFE-03 | [Dewa et al., Metals 2018, 8, 103](https://doi.org/10.3390/met8020103) | Historical bilinear interaction diagram | Branch, boundary and combined-history arithmetic verified; not a current design-code material card |
| P92-01 | [BAM dataset, version 1.0](https://zenodo.org/records/7198219) | 620 C RF/SLR/SLC experimental histories; preserve control switches and material identity | Existing research; do not restart fitting as a release gate |
| P92-02 | [NIMS Data Sheet 48B announcement](https://www.nims.go.jp/eng/press/2018/04/201804050.html) | T92/P92 creep reference; separate heats and product conditions | Source identified; data acquisition/terms audit pending |

HT-07 published reference checkpoints at 1e10 hours: radial displacements
26.1 mm (r=200 mm), 4.22 mm (r=500 mm); equivalent stresses 11.5, 17.6,
21.1 MPa at r=205, 350, 495 mm respectively. These belong to that benchmark,
not P92. Check the complete geometry, temperature field, constitutive law and
kinematics before using these numbers as acceptance targets.

Standards catalog metadata checked 2026-11-30:

| Standard | Catalog edition | Use in the evidence plan |
| --- | --- | --- |
| [E139](https://store.astm.org/standards/e139) | E139-24 | Creep/rupture test records |
| [E606/E606M](https://store.astm.org/e0606_e0606m-21.html) | E606/E606M-21 | Strain-controlled fatigue |
| [E2714](https://store.astm.org/e2714-26.html) | E2714-26 | Creep-fatigue |
| [E2368](https://store.astm.org/products-services/standards-and-publications/standards/fatigue-standards-and-fracture-standards.html) | E2368-25 | Thermomechanical fatigue; catalog confirmed, individual page timed out |
| [E1049](https://store.astm.org/standards/e1049) | E1049-85(2023) | Cycle counting |

These are public catalog identifiers, not acquired standard texts or an
edition-by-edition conformance audit. No restricted standard was downloaded.
Record the actually applicable edition and authorized clause review before
claiming compliance; do not transfer old edition clauses automatically.
Finite-element error gates remain the independently stated numerical protocols,
not a universal tolerance attributed to these test standards.

## First-batch implementation map

| ID | Existing entry points | Existing checks / work still needed |
| --- | --- | --- |
| HT-01 constant stress | `tests/test_creep_increment_precision.py`; `tests/test_sinh_creep.py`; `tests/test_norton_constant_load.py` | Distinct Norton/sinh analytical, structural and restart checks passed; installed `examples/norton_constant_load` includes readable final fields. |
| HT-02 relaxation | `tests/test_creep_fatigue_references.py::test_global_norton_relaxation_and_dwell_damage_refine_to_closed_form` | Exponents 1 and 3, 16/32/64 steps; stress and damage convergence against continuous solutions. Installed `examples/norton_relaxation` includes exact elastic preload and final fields. |
| HT-03 cylinder | `tests/test_external_inelastic_benchmark.py`; `tools/compare_creep_cylinder_histories.py`; `src/agentfem/benchmarks/inelastic.py` | Per-component stress relative-L2 <0.005, full-integration spatial refinement and four-tolerance transient self-convergence passed. Installed `examples/nafems_creep_cylinder` publishes histories and assessment. |

The cylinder retains its existing 0.5% L2 gate; broad planning targets do not
override case-specific acceptance. These metrics also differ from pointwise
table errors. Freeze both the metric and normalization, not just a percentage.
The relaxation test normalizes maximum stress error by initial stress; changing
that to instantaneous stress would define a different gate.

For the cylinder, distinguish the analytical steady-state formula from the
published Abaqus recovered-node values. The official deck uses CAX8R and a
25 mm axial extent; the current AgentFEM benchmark uses a fixed 10 mm extent
with plane strain imposed kinematically. Record that equivalence and force
normalization explicitly, rather than describing the two meshes as identical.
The printed formula coefficient is rounded; retain the exact analytical
derivation used by the implementation when checking tight numerical tolerances.

## External materials: what is actually retained

- BAM 7198219 v1.0: three original `.lis` files found locally. SHA-256 values
  rechecked against the existing 2026-11-14 audit; all three match. The source
  record declares CC BY 4.0. Preserve author attribution and state any changes.
- NAFEMS/Abaqus: the official CAX8R input was downloaded to the workspace-local
  source cache on 2026-11-29; its 870-byte original and SHA-256 are recorded in
  `evidence/creep/sources-051.json`. It is not redistributed in the repository;
  redistribution permission remains unestablished. Analytical checks are
  repository-owned implementations, distinct from the commercial input.
- COMSOL: official examples are indexed by version and intended numerical
  question in the source register above. The HT-07 version-6.4 reference page
  is cached outside the repository with its acquisition date and SHA-256 in
  the source register. Model archives and executed commercial runs are not
  yet acquired/performed; the full page is not redistributed with the package.
- NIMS 48B: publication identified; full data and terms still need inspection.
- ASTM: public catalog/scope references only. Store edition and applicable
  clause identifiers after authorized review, not copies of restricted text.

Do not overwrite the previous P92 research records. Their failed transfers and
source caveats remain part of the evidence, while new generic verification
proceeds independently of further parameter fitting.

The [commercial material-reference audit](../internal/commercial_material_reference_audit_20261130.md)
records why HT-05/06 must not be approximated by retuning a different existing
law. Both official pages are retained with hashes; their target datasets and
commercial model execution remain separate acquisition/verification steps.

## Reproducible report checklist

Use these sections in each benchmark report (existing report formats can stay):

1. Purpose and capability; source ID, citation, version and license.
2. Original-file hashes; conversions or digitization and their uncertainties.
3. Equations, geometry, units, parameters, control history and physical time.
4. Reference observables, locations/times, normalization and frozen tolerances.
5. Code commit, environment, exact commands and input/output identities.
6. Comparison tables/curves; spatial and temporal convergence separately.
7. Recovery/rollback checks where history is present.
8. Outcome, discrepancies, supported scope and next action.

Label comparisons as **analytical**, **published commercial reference**,
**executed commercial cross-check**, or **experimental**. An executed
cross-check additionally needs the other solver's version, input and output.

## Updating this collection

The [spatial thermal/life follow-up](../internal/spatial_thermal_life_20261129.md)
adds a solved nonuniform-temperature creep/life fixture and the public
solids4foam hot-cylinder analytical reference (source HT-08). It retains the
coarse-grid failure, independent radial refinement, installed-project evidence
and resulting output-diagnostic corrections.

Add a source once, then link it from tests and reports. Preserve immutable raw
files; put converted tables alongside their extraction provenance. Reuse the
existing `evidence/creep/` collection, not another runtime framework. Do not
check large raw datasets into the Python distribution. Source/index checks
are documentation acceptance, not a fresh numerical benchmark pass.

Documentation checks on 2026-11-28: all three BAM SHA-256 values matched;
manifest artifact paths and relative links in this guide and the release plan
resolved; `git diff --check` passed; MkDocs built successfully into a temporary
directory without regenerating the repository's local `site/`. Existing pages
omitted from navigation remain reported by MkDocs. No numerical tests or full
CI were launched for this documentation-only organization batch.
