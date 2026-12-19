# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Machine-readable verification inventory.

The registry does not replace tests. It links every present capability claim
to a reference problem, a criterion, executable evidence, and a maturity
boundary so that functionality cannot silently outrun verification.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkSpec:
    """One verification obligation and its executable evidence."""

    identifier: str
    capability: str
    level: str
    reference: str
    criterion: str
    automated_test: str
    status: str = "automated"
    evidence: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, str]:
        return {
            "identifier": self.identifier,
            "capability": self.capability,
            "level": self.level,
            "reference": self.reference,
            "criterion": self.criterion,
            "automated_test": self.automated_test,
            "status": self.status,
            "evidence": self.evidence,
        }


_BENCHMARKS = (
    BenchmarkSpec(
        identifier="barlat_lian_endpoint_and_shell_patch",
        capability="barlat_lian",
        level="material_point_and_finite_element",
        reference="Barlat and Lian (1989), doi:10.1016/0749-6419(89)90019-3",
        criterion=(
            "spectral yield and associated flow, volume preservation, finite-difference "
            "tangent, uniaxial shell patch, rollback and restart identity"
        ),
        automated_test="tests/test_barlat_lian.py",
    ),
    BenchmarkSpec(
        identifier="saint_venant_kirchhoff_material_and_patch",
        capability="saint_venant_kirchhoff",
        level="material_point_and_finite_element",
        reference="Green-Lagrange quadratic energy; exact S33=0 condensation; homogeneous affine solution",
        criterion="energy/tangent finite differences, rigid-rotation objectivity and 2D/3D standard-step patch agreement",
        automated_test="tests/test_geometric_elasticity.py",
    ),
    BenchmarkSpec(
        identifier="cae_reliability_cliffs",
        capability="scientific_verification",
        level="workflow",
        reference="knowledge/benchmarks/cae_reliability_cliffs.json",
        criterion=(
            "orientation covariance, discretization convergence, theory "
            "applicability, and dataset trust gates remain explicit"
        ),
        automated_test=(
            "tests/test_verification.py tests/test_release_goldens.py "
            "tests/test_campaigns.py"
        ),
        status="partial_automated_suite",
    ),
    BenchmarkSpec(
        identifier="linear_static_cantilever",
        capability="linear_elasticity",
        level="finite_element",
        reference="knowledge/benchmarks/linear_static_cantilever.json",
        criterion="fixed Q2 release mesh reproduces the versioned maximum displacement",
        automated_test="python examples/static_elasticity_2d.py",
        status="release_regression",
    ),
    BenchmarkSpec(
        identifier="linear_cantilever_modal",
        capability="structural_modal_analysis",
        level="finite_element",
        reference="knowledge/benchmarks/linear_cantilever_modal.json",
        criterion=(
            "the public Q2 cantilever modal Step remains within 3.5 percent "
            "of its Euler--Bernoulli first-mode reference, closes every "
            "eigenpair below 1e-7 relative residual, and reproduces the "
            "serial spectrum with two MPI ranks"
        ),
        automated_test="tests/test_dynamics.py tests/test_parallel_modal.py",
        status="experimental_automated_foundation",
        evidence=("finite_element", "mpi", "analytical_reference"),
    ),
    BenchmarkSpec(
        identifier="nafems_r0016_test5h_forced_vibration",
        capability="structural_harmonic_response",
        level="external_finite_element_benchmark",
        reference="knowledge/benchmarks/nafems_r0016_test5h_forced_vibration.json",
        criterion=(
            "the declared complete-Q2 single mesh recovers the published "
            "Test 5H frequency, displacement and recovered extreme-fibre "
            "stress within AgentFEM's self-defined 1%, 2% and 3% gates, "
            "while algebraic residual, cycle-energy balance and loaded-area "
            "checks close independently"
        ),
        automated_test="tests/test_external_forced_vibration_benchmark.py",
        status="automated_external_single_mesh_comparison",
        evidence=(
            "external_reference",
            "finite_element",
            "direct_frequency_domain",
            "rayleigh_damping",
            "energy_balance",
            "stress_recovery",
        ),
    ),
    BenchmarkSpec(
        identifier="nafems_r0016_test5h_spatial_refinement",
        capability="structural_harmonic_response",
        level="external_finite_element_refinement",
        reference=(
            "knowledge/benchmarks/nafems_r0016_test5h_spatial_refinement.json"
        ),
        criterion=(
            "three successively refined complete-Q2 meshes pass the separate "
            "Test 5H comparison and close the final changes in discrete peak "
            "frequency, displacement and declared recovered stress below the "
            "AgentFEM 1% stability gate without asserting an observed order"
        ),
        automated_test=(
            "tests/test_external_forced_vibration_benchmark.py "
            "-k spatial_refinement"
        ),
        status="opt_in_automated_peak_observable_spatial_refinement_stability",
        evidence=(
            "external_reference",
            "finite_element",
            "spatial_refinement",
            "direct_frequency_domain",
            "energy_balance",
            "stress_recovery",
        ),
    ),
    BenchmarkSpec(
        identifier="elasticity_foundation",
        capability="linear_elasticity",
        level="finite_element",
        reference="knowledge/benchmarks/elasticity_foundation.json",
        criterion=(
            "a displacement-controlled 3D patch reproduces constant strain and "
            "stress, a two-material series bar preserves regional fields, and "
            "named-boundary reactions close the applied load in serial and MPI"
        ),
        automated_test=(
            "tests/test_results.py -k 'displacement_controlled_3d or "
            "two_material_elastic_bar'; tests/test_parallel_results.py"
        ),
        status="release_regression",
    ),
    BenchmarkSpec(
        identifier="composite_orientation_laminate_and_fabric_foundation",
        capability="fabric_surface",
        level="finite_element",
        reference=(
            "docs/composite_materials_and_forming.md; classical laminate theory; "
            "Liang-Colmars-Boisse fibrous-shell kinematic separation"
        ),
        criterion=(
            "material-frame rotation preserves elastic energy, a symmetric "
            "cross-ply has B=0, section-point identities remain stable, and "
            "woven yarn tension, trellising shear, and bending retain "
            "independent zero-state and energy responses; the membrane Step "
            "solves a loaded patch with positive Jacobian and energy while "
            "objective director measures pass rigid-rotation checks; the "
            "neighbor-reconstructed bending chain has exact first/second "
            "actions and closes global virtual work under two MPI ranks"
        ),
        automated_test=(
            "tests/test_composite_materials.py; tests/test_mesh_neighborhood.py; "
            "tests/test_fibrous_shell_reconstruction.py; "
            "tests/test_fiber_bending_operator.py; "
            "tests/test_cell_average_gradient.py; "
            "tests/test_convected_cell_fiber.py; "
            "tests/test_parallel_mesh_semantics.py -k neighborhood"
        ),
        status="automated_experimental_global_patch",
        evidence=(
            "material_point",
            "finite_element",
            "analytical_invariants",
            "failure_behavior",
            "consistent_tangent",
            "mpi_virtual_work",
        ),
    ),
    BenchmarkSpec(
        identifier="nafems_le10_3d_elasticity",
        capability="linear_elasticity",
        level="external_finite_element_benchmark",
        reference="knowledge/benchmarks/nafems_le10_3d_elasticity.json",
        criterion=(
            "the canonical 3D static-solid workflow recovers the published "
            "NAFEMS LE10 sigma_yy(D) target within 5% while force and energy "
            "balances close below 1e-9"
        ),
        automated_test="tests/test_external_elasticity_3d_benchmark.py",
        status="external_release_regression",
        evidence=(
            "external_reference",
            "finite_element",
            "stress_recovery",
            "force_balance",
            "energy_balance",
        ),
    ),
    BenchmarkSpec(
        identifier="lefm_center_crack_mode_i",
        capability="linear_elastic_fracture_mechanics",
        level="finite_element_and_postprocess",
        reference="knowledge/benchmarks/lefm_center_crack_mode_i.json",
        criterion=(
            "a public P2 split-mesh solve recovers the infinite-plate Mode-I "
            "stress intensity within 3%, J within 5%, and three-domain path "
            "variation below 2%"
        ),
        automated_test=(
            "tests/test_fracture_fem.py; tests/test_parallel_fracture_fem.py"
        ),
        status="experimental_automated_foundation",
        evidence=("finite_element", "postprocess", "failure_behavior", "mpi"),
    ),
    BenchmarkSpec(
        identifier="axisymmetric_lame_cylinder",
        capability="axisymmetric_solid",
        level="finite_element",
        reference="knowledge/benchmarks/axisymmetric_lame_cylinder.json",
        criterion=(
            "a public Q2 meridian model reproduces Lamé radial displacement, "
            "full (r,theta,z) fields, revolved surface measure, and total force"
        ),
        automated_test="tests/test_common_workflows.py -k axisymmetric",
        status="release_regression",
    ),
    BenchmarkSpec(
        identifier="operator_contracts",
        capability="operator_systems",
        level="interface",
        reference="knowledge/benchmarks/operator_contracts.json",
        criterion=(
            "operator roles match UFL arity, first-order systems reject role "
            "mismatch, and residual linearization records K_t = dR/du"
        ),
        automated_test="tests/test_operators.py",
    ),
    BenchmarkSpec(
        identifier="abaqus_explicit_deformable_rigid_finite_sliding",
        capability="explicit_rigid_contact",
        level="external_protocol_and_component_evidence",
        reference=(
            "knowledge/benchmarks/"
            "abaqus_explicit_finite_sliding_contact.json"
        ),
        criterion=(
            "the public two-stage Abaqus protocol establishes frictionless "
            "normal contact before activating mu=0.3 and prescribed sliding; "
            "accepted AgentFEM evidence must close normal balance, the "
            "Coulomb cap, action-reaction, nonnegative dissipation, stable "
            "finite-slide identity and serial/MPI agreement"
        ),
        automated_test=(
            "tests/test_external_contact_benchmark.py; "
            "tests/test_dolfinx_explicit_contact.py -k "
            "'moving_triangle or friction or moving_routed'"
        ),
        status="external_full_fem_gate_defined_not_run",
        evidence=(
            "external_reference",
            "operator",
            "finite_sliding",
            "friction",
            "failure_behavior",
            "mpi_component_evidence",
        ),
    ),
    BenchmarkSpec(
        identifier="neo_hookean_energy_gradient",
        capability="neo_hookean",
        level="material_point_and_finite_element",
        reference="DOLFINx hyperelasticity demo; compressible Neo-Hookean energy",
        criterion="analytical first Piola stress matches a centered energy derivative",
        automated_test="tests/test_constitutive_models.py::test_neo_hookean_nominal_stress_is_energy_derivative",
    ),
    BenchmarkSpec(
        identifier="linear_viscoelastic_spectrum",
        capability="linear_viscoelasticity",
        level="material_point_and_postprocess",
        reference="knowledge/benchmarks/linear_viscoelastic_spectrum.json",
        criterion=(
            "generalized-Maxwell relaxation and complex-modulus limits, exact "
            "state update and dissipation, temperature shifts, positive Prony "
            "fit, FFT, FRF, and free-decay observables satisfy their analytical "
            "contracts"
        ),
        automated_test="tests/test_viscoelasticity.py tests/test_dynamics.py",
        status="experimental_automated_foundation",
        evidence=("material_point", "postprocess", "state_transaction"),
    ),
    BenchmarkSpec(
        identifier="global_viscoelastic_relaxation",
        capability="linear_viscoelasticity",
        level="finite_element",
        reference="knowledge/benchmarks/global_viscoelastic_relaxation.json",
        criterion=(
            "a three-dimensional ramp-and-hold patch matches the exact "
            "generalized-Maxwell stress, closes its constitutive energy ledger, "
            "and preserves state across restart"
        ),
        automated_test="tests/test_viscoelasticity.py",
        status="automated_analytical_verification",
        evidence=(
            "finite_element",
            "state_transaction",
            "energy_balance",
            "mpi",
            "restart",
            "temperature_shift",
        ),
    ),
    BenchmarkSpec(
        identifier="abaqus_viscoelastic_rod",
        capability="linear_viscoelasticity",
        level="finite_element_external",
        reference="knowledge/benchmarks/abaqus_viscoelastic_rod.json",
        criterion=(
            "a three-dimensional traction-controlled rod matches the published "
            "Abaqus short- and long-time strain and Poisson-ratio response"
        ),
        automated_test=(
            "tests/test_viscoelasticity.py::"
            "test_global_generalized_maxwell_matches_public_abaqus_viscoelastic_rod"
        ),
        status="automated_external_structural_verification",
        evidence=(
            "finite_element",
            "external_reference",
            "traction_control",
            "nonuniform_time_grid",
            "near_incompressibility",
        ),
    ),
    BenchmarkSpec(
        identifier="neo_hookean_displacement_patch",
        capability="neo_hookean",
        level="finite_element",
        reference="displacement-controlled homogeneous patch",
        criterion="PETSc SNES converges and prescribed displacement is recovered",
        automated_test="tests/test_constitutive_models.py::test_neo_hookean_model_step_solves_a_displacement_controlled_patch",
    ),
    BenchmarkSpec(
        identifier="neo_hookean_release",
        capability="neo_hookean",
        level="finite_element",
        reference="knowledge/benchmarks/neo_hookean_release.json",
        criterion=(
            "versioned energy, first-Piola stress, positive J, and a "
            "displacement-controlled FEM patch remain consistent"
        ),
        automated_test="tests/test_constitutive_models.py -k neo_hookean",
        status="release_regression",
    ),
    BenchmarkSpec(
        identifier="plane_stress_thin_3d_crosscheck",
        capability="neo_hookean_plane_stress",
        level="finite_element",
        reference="knowledge/benchmarks/plane_stress_thin_3d_crosscheck.json",
        criterion=(
            "condensed plane-stress nominal stress and energy match a thin "
            "three-dimensional affine FEM patch with traction-free transverse stress"
        ),
        automated_test=(
            "tests/test_dynamic_fracture_benchmarks.py::"
            "test_plane_stress_matches_thin_three_dimensional_affine_patch"
        ),
        status="experimental_geometry_crosscheck",
    ),
    BenchmarkSpec(
        identifier="distributed_cohesive_force",
        capability="dynamic_cohesive_fracture",
        level="workflow",
        reference="knowledge/benchmarks/distributed_cohesive_force.json",
        criterion=(
            "two MPI ranks assemble every physical interface facet once, close "
            "force and energy, and restart the split-interface Explicit state on one rank"
        ),
        automated_test=(
            "tests/test_parallel_cohesive.py; "
            "tests/portable_cohesive_dynamics_driver.py"
        ),
        status="experimental_mpi_reference",
    ),
    BenchmarkSpec(
        identifier="c3d10h_periodic_cell",
        capability="mixed_neo_hookean",
        level="workflow",
        reference="knowledge/benchmarks/c3d10h_periodic_cell.json",
        criterion=(
            "a direct C3D10H source selects P2/DG0 mixed periodic equilibrium "
            "and satisfies its versioned "
            "stress, volume, positive-J, and equation-mismatch contract"
        ),
        automated_test=(
            "tests/test_abaqus_interop.py -k direct_c3d10h; "
            "tests/test_engineering_workflows.py -k mixed_hybrid_affine"
        ),
        status="manual_large_mesh_release_regression",
    ),
    BenchmarkSpec(
        identifier="j2_radial_return",
        capability="j2_plasticity",
        level="material_point",
        reference="closest-point radial return for Mises plasticity",
        criterion="updated stress lies on the hardened yield surface",
        automated_test="tests/test_constitutive_models.py::test_j2_radial_return_lands_on_the_hardened_yield_surface",
    ),
    BenchmarkSpec(
        identifier="j2_algorithmic_tangent",
        capability="j2_plasticity",
        level="material_point",
        reference="directional derivative of the radial-return mapping",
        criterion="analytical algorithmic tangent matches a centered derivative",
        automated_test="tests/test_p1_platform.py::test_j2_algorithmic_tangent_matches_return_map_derivative",
    ),
    BenchmarkSpec(
        identifier="j2_global_restart",
        capability="j2_plasticity",
        level="finite_element",
        reference="knowledge/benchmarks/j2_global_restart.json",
        criterion=(
            "uninterrupted and checkpoint/restarted paths recover U, PEEQ, and "
            "history; a uniaxial patch matches the analytical hardening path"
        ),
        automated_test="tests/test_p1_platform.py -k global_j2",
    ),
    BenchmarkSpec(
        identifier="j2_multielement_patch",
        capability="j2_plasticity",
        level="finite_element",
        reference="knowledge/benchmarks/j2_multielement_patch.json",
        criterion=(
            "a multi-element 3D displacement-controlled patch reproduces the "
            "analytical isotropic-hardening path, uniform PEEQ, and work-energy closure"
        ),
        automated_test=(
            "tests/test_p1_platform.py::"
            "test_global_j2_multielement_patch_matches_the_uniaxial_golden"
        ),
    ),
    BenchmarkSpec(
        identifier="j2_nonuniform_bending",
        capability="j2_plasticity",
        level="finite_element",
        reference="knowledge/benchmarks/j2_nonuniform_bending.json",
        criterion=(
            "a displacement-controlled 3D cantilever retains simultaneous "
            "elastic/plastic points, nonuniform PEEQ, and work-energy closure"
        ),
        automated_test=(
            "tests/test_p1_platform.py::"
            "test_global_j2_nonuniform_bending_path_localizes_plastic_state"
        ),
    ),
    BenchmarkSpec(
        identifier="j2_thick_cylinder_mpi",
        capability="j2_plasticity",
        level="external_structural_mpi",
        reference="knowledge/benchmarks/j2_thick_cylinder_mpi.json",
        criterion=(
            "a 3D plane-strain extrusion of the public Comet-FEniCSx "
            "pressurised cylinder brackets the analytical Lamé/Mises first-"
            "yield pressure and preserves displacement and quadrature state "
            "between one and two MPI ranks"
        ),
        automated_test=(
            "tests/test_external_inelastic_benchmark.py; "
            "tests/external_inelastic_benchmark_driver.py"
        ),
        status="automated_external_structural_mpi",
    ),
    BenchmarkSpec(
        identifier="finite_strain_j2_material_paths",
        capability="finite_strain_j2_plasticity",
        level="finite_element_mpi_restart",
        reference="knowledge/benchmarks/finite_strain_j2_material_paths.json",
        criterion=(
            "multiplicative logarithmic J2 preserves objectivity and plastic "
            "volume, satisfies the updated yield surface, retains irreversible "
            "history, matches an independent dP/dF check, and rolls quadrature "
            "state back atomically after a local failure; multi-element serial "
            "ordinary strong-boundary and affine/MPC total-Lagrangian patches "
            "consume P and dP/dF, enforce physical cutback, preserve reference-"
            "load reaction evidence, and resume from portable checkpoints after "
            "a change in MPI partition count"
        ),
        automated_test=(
            "tests/test_finite_strain_plasticity.py; "
            "tests/test_finite_strain_j2_standard.py; "
            "tests/finite_strain_j2_mpi_driver.py; "
            "tests/portable_finite_strain_j2_driver.py"
        ),
        status="experimental_automated_global_mpi_restart",
        evidence=(
            "material_point",
            "finite_element",
            "mpi",
            "restart",
            "failure_behavior",
            "portable_state_identity",
        ),
    ),
    BenchmarkSpec(
        identifier="finite_strain_j2_lewandowski_2023_beam",
        capability="finite_strain_j2_plasticity",
        level="external_structural_promotion_gate",
        reference=(
            "knowledge/benchmarks/finite_strain_j2_lewandowski_2023_beam.json"
        ),
        criterion=(
            "the public ordinary strong-boundary provider reproduces an "
            "independently reexecuted, content-bound Lewandowski et al. "
            "self-weight beam curve after observer reconciliation, mesh and "
            "increment convergence, MPI equivalence and restart equivalence"
        ),
        automated_test=(
            "tests/test_lewandowski_2023_self_weight_beam.py; "
            "tests/lewandowski_2023_self_weight_beam_driver.py"
        ),
        status="external_release_regression",
        evidence=(
            "external_gate_defined",
            "external",
            "external_reference_execution",
            "content_bound_reference_curve",
            "accepted_curve_contract",
            "mesh_convergence",
            "increment_convergence",
            "mpi",
            "restart",
            "public_strong_provider",
            "provenance",
            "failure_behavior",
        ),
    ),
    BenchmarkSpec(
        identifier="finite_strain_j2_periodic_void",
        capability="finite_strain_j2_plasticity",
        level="finite_element_fixed_stack_regression_and_opt_in_refinement",
        reference=(
            "knowledge/benchmarks/finite_strain_j2_periodic_void.json"
        ),
        criterion=(
            "after the declared runtime stack and portable mesh identity match, "
            "a fixed h/L=0.25 two-increment spherical-void cell reproduces its "
            "versioned macroscopic first-Piola stress, physical-weighted PEEQ "
            "distribution, and solid fraction; a separate opt-in two-to-four "
            "increment and successive-mesh check tests numerical stability "
            "without claiming asymptotic mesh convergence, GCI, or external "
            "validation"
        ),
        automated_test=(
            "tests/test_periodic_void_fixture.py; "
            "tests/parallel_periodic_void_j2_driver.py"
        ),
        status="automated_fixed_stack_regression_experimental_science",
        evidence=(
            "finite_element",
            "fixed_stack_regression",
            "portable_mesh_identity",
            "quadrature_statistics",
            "hill_mandel",
            "mpi",
            "successive_refinement_opt_in",
        ),
    ),
    BenchmarkSpec(
        identifier="finite_strain_j2_periodic_multi_void",
        capability="finite_strain_j2_plasticity",
        level="finite_element_fixed_stack_refinement_mpi_restart",
        reference=(
            "knowledge/benchmarks/finite_strain_j2_periodic_multi_void.json"
        ),
        criterion=(
            "one deterministic four-void periodic realization preserves its "
            "scientific, mesh and constraint identities; reproduces the "
            "versioned h/L=0.16 macroscopic stress, physical-weighted PEEQ "
            "distribution and solid fraction; passes three-level successive-"
            "refinement stability, one-rank/two-rank equivalence and midpoint "
            "checkpoint/restart without claiming stochastic representativeness, "
            "formal GCI or external validation"
        ),
        automated_test=(
            "tests/test_periodic_multi_void_fixture.py; "
            "tests/test_multi_void_rve_golden.py; "
            "tests/multi_void_rve_golden_driver.py; "
            "tests/multi_void_rve_restart_driver.py"
        ),
        status="automated_fixed_stack_refinement_mpi_restart_experimental_science",
        evidence=(
            "finite_element",
            "deterministic_realization",
            "fixed_stack_regression",
            "portable_mesh_identity",
            "quadrature_statistics",
            "hill_mandel",
            "successive_refinement",
            "mpi",
            "restart",
            "failure_behavior",
        ),
    ),
    BenchmarkSpec(
        identifier="finite_strain_j2_zhang_2021_table5",
        capability="finite_strain_j2_plasticity",
        level="external_periodic_composite_promotion_gate",
        reference=(
            "knowledge/benchmarks/finite_strain_j2_zhang_2021_table5.json"
        ),
        criterion=(
            "the published two-inclusion/one-void periodic composite must "
            "reproduce Table 5 first-Piola stress, primal Hencky elastic "
            "energy, and effective tangent within 3 percent after mesh, "
            "plane-strain formulation, cell-size, and serial/MPI convergence"
        ),
        automated_test=(
            "tests/test_zhang_2021_periodic_composite.py; "
            "tests/zhang_2021_plane_strain_driver.py; "
            "tests/zhang_2021_periodic_composite_driver.py (thin-3D diagnostic)"
        ),
        status="experimental_external_fixture_not_promoted",
        evidence=(
            "external_reference",
            "geometry",
            "regional_materials",
            "periodic_constraint",
            "failure_behavior",
        ),
    ),
    BenchmarkSpec(
        identifier="creep_nafems_r0027_test7",
        capability="power_law_creep",
        level="external_structural_verification",
        reference="knowledge/benchmarks/creep_nafems_r0027_test7.json",
        criterion=(
            "a native Q2 axisymmetric meridian keeps radial, hoop, and axial "
            "stress errors below 0.5 percent and converges under one/two/four-cell refinement"
        ),
        automated_test=(
            "tests/test_external_inelastic_benchmark.py::"
            "test_axisymmetric_nafems_creep_reaches_subpercent_stress_error"
        ),
        status="automated_external_structural_verification",
    ),
    BenchmarkSpec(
        identifier="thermoelastic_free_expansion",
        capability="thermoelasticity",
        level="finite_element",
        reference="knowledge/benchmarks/thermoelastic_free_expansion.json",
        criterion="free displacement equals alpha DeltaT L",
        automated_test="tests/test_p1_platform.py::test_thermoelastic_material_arrhenius_creep_and_free_expansion",
    ),
    BenchmarkSpec(
        identifier="thermal_cylinder_spatial_reference",
        capability="thermoelasticity",
        level="finite_element",
        reference="docs/internal/thermal_cylinder_protocol_20261129.md",
        criterion="Solved temperature and unsmoothed radial/hoop stress converge; each relative L2 <1%",
        automated_test="tests/test_thermal_cylinder_reference.py",
        evidence=("analytical_reference", "spatial_refinement", "sequential_heat_transfer"),
    ),
    BenchmarkSpec(
        identifier="nonuniform_thermal_creep_to_life",
        capability="power_law_creep",
        level="finite_element_and_postprocess",
        reference="docs/internal/nonuniform_thermal_life_protocol_20261129.md",
        criterion="Spatial stress/creep errors <5%; final mean stress <1%; same-point damage errors <5%; restart preserved",
        automated_test="tests/test_nonuniform_thermal_life.py",
        evidence=("analytical_reference", "restart", "spatial_refinement", "temporal_refinement"),
    ),
    BenchmarkSpec(
        identifier="transient_heat_release",
        capability="transient_heat",
        level="finite_element",
        reference="knowledge/benchmarks/transient_heat_release.json",
        criterion="five implicit-Euler increments reproduce the versioned mean temperature",
        automated_test="AGENTFEM_RELEASE_SMOKE=1 python examples/transient_heat_2d.py",
        status="release_regression",
    ),
    BenchmarkSpec(
        identifier="wave_release",
        capability="structural_dynamics",
        level="finite_element",
        reference="knowledge/benchmarks/wave_release.json",
        criterion=(
            "a reduced two-material explicit workflow reproduces wave speeds, "
            "Courant number, receiver response, and periodic compatibility"
        ),
        automated_test=(
            "tests/test_release_goldens.py::"
            "test_wave_release_patch_matches_versioned_golden"
        ),
        status="release_regression",
    ),
    BenchmarkSpec(
        identifier="cohesive_mode_i_v0",
        capability="dynamic_cohesive_fracture",
        level="material_point_and_interface_element",
        reference="docs/dynamic_cohesive_fracture_architecture.md#v0----local-mathematics",
        criterion=(
            "bilinear envelope area equals fracture energy; irreversible "
            "loading paths, closure, precrack, equal-opposite facet forces, "
            "and interface splitting identities remain exact"
        ),
        automated_test="tests/test_interfaces.py",
        status="experimental_regression",
    ),
    BenchmarkSpec(
        identifier="finite_strain_explicit_v0",
        capability="dynamic_cohesive_fracture",
        level="finite_element_foundation",
        reference="docs/dynamic_cohesive_fracture_architecture.md#bulk-dynamics",
        criterion=(
            "Neo-Hookean dynamics selects the Total-Lagrangian Explicit "
            "provider, preserves rigid-rotation objectivity, reports the "
            "constitutive energy, and cannot silently lower to linear elasticity"
        ),
        automated_test="tests/test_dynamic_fracture.py",
        status="experimental_regression",
    ),
    BenchmarkSpec(
        identifier="cohesive_global_state_v0",
        capability="dynamic_cohesive_fracture",
        level="serial_global_consumer",
        reference="docs/dynamic_cohesive_fracture_architecture.md#state-ownership",
        criterion=(
            "bulk and cohesive residuals share accepted-step commit/rollback, "
            "typed energy, stable-step evidence, and checkpoint state identity"
        ),
        automated_test="tests/test_global_cohesive_residual.py",
        status="experimental_regression",
    ),
    BenchmarkSpec(
        identifier="mixed_mode_bending_external_contract",
        capability="mixed_mode_cohesive_fracture",
        level="external_curve_contract",
        reference=(
            "knowledge/benchmarks/mixed_mode_bending_external_contract.json"
        ),
        criterion=(
            "the assembled elastic fixture recovers GI/GII independently by "
            "two-dimensional VCCT, closes total G against its compliance "
            "derivative, and compares its partition with Reeder--Crews; the "
            "SHA-pinned NASA/CR-2012-217562 80%-Mode-II curve is available for "
            "a source-declared cohesive propagation comparison"
        ),
        automated_test="tests/test_mixed_mode_benchmark.py",
        status="external_curve_pinned_solver_reproduction_pending",
        evidence=(
            "finite_element",
            "independent_mode_partition",
            "compliance_energy_closure",
            "external_curve_identity",
            "failure_behavior",
        ),
    ),
    BenchmarkSpec(
        identifier="delamination_structural_family",
        capability="mixed_mode_cohesive_fracture",
        level="assembled_dcb_and_enf_propagation_foundation",
        reference="knowledge/benchmarks/delamination_structural_family.json",
        criterion=(
            "an assembled Q1 bulk and paired-facet DCB model produces an "
            "increasing structure-level compliance curve on aligned precrack "
            "geometries; a separate displacement-controlled path must commit "
            "irreversible cohesive state and retain reaction, crack-front and "
            "work-energy evidence; an independent assembled ENF provider must "
            "recover Mode-II compliance and refinement evidence, then exercise "
            "irreversible shear-driven growth with Mode-II and work-energy "
            "evidence; promotion still requires source-identified DCB/ENF "
            "propagation and MMB execution"
        ),
        automated_test=(
            "tests/test_delamination_fem_benchmark.py; "
            "tests/test_enf_fem_benchmark.py; "
            "tests/test_mixed_mode_benchmark.py"
        ),
        status="assembled_dcb_and_enf_propagation_regressions_passed",
        evidence=(
            "finite_element",
            "cohesive_interface",
            "compliance_curve",
            "analytical_oracle",
            "convergence_contract",
            "cohesive_propagation",
            "mode_ii_compliance",
            "mode_ii_cohesive_propagation",
            "work_energy_balance",
            "failure_behavior",
        ),
    ),
    BenchmarkSpec(
        identifier="finite_strain_incremental_waves_v1",
        capability="dynamic_cohesive_fracture",
        level="constitutive_and_homogeneous_prestrain",
        reference="knowledge/benchmarks/finite_strain_incremental_waves_v1.json",
        criterion=(
            "the analytical Neo-Hookean material tangent matches finite "
            "differences, the unstretched acoustic tensor recovers c_s/c_d, "
            "and current/reference propagation directions transform consistently"
        ),
        automated_test=(
            "tests/test_dynamic_fracture.py -k "
            "'acoustic_tensor or prestrained_wave or material_tangent'"
        ),
        status="experimental_v1_automated",
    ),
    BenchmarkSpec(
        identifier="dynamic_fracture_energy_v2",
        capability="dynamic_cohesive_fracture",
        level="finite_element_energy_convergence",
        reference="knowledge/benchmarks/dynamic_fracture_energy_v2.json",
        criterion=(
            "no-fracture mechanical energy converges under mesh refinement; "
            "complete interface separation dissipates exactly Gamma and the "
            "full external/internal/kinetic/fracture ledger converges in time"
        ),
        automated_test=(
            "tests/test_dynamic_fracture_benchmarks.py::"
            "test_v2_cohesive_dissipation_is_exact_and_energy_error_converges"
        ),
        status="experimental_v2_automated",
    ),
    BenchmarkSpec(
        identifier="classical_sub_rayleigh_crack_v3",
        capability="dynamic_cohesive_fracture",
        level="finite_element_dynamic_crack_guardrail",
        reference="knowledge/benchmarks/classical_sub_rayleigh_crack_v3.json",
        criterion=(
            "a precracked cohesive strip advances multiple facets while its "
            "window-fitted speed remains below c_R under mesh, time-step, and "
            "declared mass-damping perturbations with typed energy closure"
        ),
        automated_test=(
            "tests/test_dynamic_fracture_benchmarks.py::"
            "test_v3_classical_crack_remains_sub_rayleigh_under_refinement_and_damping"
        ),
        status="experimental_v3_guardrail_automated",
    ),
    BenchmarkSpec(
        identifier="creep_closed_forms",
        capability="power_law_creep",
        level="material_point",
        reference="Abaqus verification of creep integration",
        criterion="constant-stress creep matches the integrated power law and relaxation decays",
        automated_test="tests/test_constitutive_models.py::test_power_law_creep_matches_constant_stress_and_relaxation_solutions",
    ),
    BenchmarkSpec(
        identifier="chaboche_combined_hardening",
        capability="chaboche_plasticity",
        level="external_material_point_paths_and_global_axisymmetric_crosscheck",
        reference="knowledge/benchmarks/chaboche_combined_hardening.json",
        criterion=(
            "the official OFHC copper symmetric and tension--torsion paths "
            "recover published PEEQ and saturated normal stress within the "
            "AgentFEM 1% gates; the official 316-steel asymmetric path closes "
            "stress control and reproduces the published one-versus-two-"
            "backstress trend; a uniform axisymmetric global model matches "
            "the independent material-point path; energy, transaction and "
            "restart contracts remain closed"
        ),
        automated_test=(
            "tests/test_external_cyclic_plasticity.py; "
            "tests/test_plastic_material_history.py; "
            "tests/test_p1_platform.py -k global_chaboche_cycle"
        ),
        status="automated_external_material_point_comparison",
        evidence=(
            "external_reference",
            "material_point",
            "mixed_control",
            "asymmetric_stress_control",
            "ratcheting_trend",
            "axisymmetric_global_equilibrium",
            "energy_balance",
            "checkpoint_restart",
        ),
    ),
    BenchmarkSpec(
        identifier="coupled_creep_plasticity_cycle",
        capability="coupled_creep_plasticity",
        level="material_point_and_finite_element",
        reference="docs/creep_fatigue_verification.md",
        criterion=(
            "simultaneous equations and fixed-old-state tangent hold on nonproportional "
            "paths; 3D cycle agrees with independent uniaxial equations; joint-state "
            "cutback, thermal-history restart and corrupted restart rejection pass; "
            "independent rotating thermal paths and nonuniform fields refine in time/space"
        ),
        automated_test=(
            "tests/test_coupled_creep_plasticity.py "
            "tests/test_creep_plasticity_rotating_reference.py "
            "tests/test_creep_manufactured_field.py"
        ),
        status="automated_experimental_global_patch",
    ),
    BenchmarkSpec(
        identifier="creep_elastic_followup",
        capability="power_law_creep",
        level="finite_element",
        reference="docs/creep_fatigue_verification.md",
        criterion=(
            "ordinary regional creep reproduces independent series-shear relaxation "
            "with elastic follow-up ratios 2 and 5, first-order time convergence, "
            "interface traction balance and zero creep in the elastic region"
        ),
        automated_test="tests/test_creep_elastic_followup.py",
        status="automated_analytical_reference",
    ),
    BenchmarkSpec(
        identifier="sinh_creep_update_and_hold",
        capability="sinh_creep",
        level="material_point_and_finite_element",
        reference="docs/solution_procedures_and_thermal_creep.md",
        criterion=(
            "independent n=1 relaxation has first-order time convergence; "
            "fixed-old-state tangent, scalar/batch histories, serial held "
            "stress and complete checkpoint continuation agree"
        ),
        automated_test="tests/test_sinh_creep.py",
        status="automated_experimental_global_patch",
    ),
    BenchmarkSpec(
        identifier="implicit_creep_relaxation",
        capability="power_law_creep",
        level="finite_element",
        reference="knowledge/benchmarks/implicit_creep_relaxation.json",
        criterion=(
            "a 3D constant-strain bar follows the analytical relaxation path; "
            "state-limit cutback and checkpoint restart preserve accepted state"
        ),
        automated_test="tests/test_p1_platform.py -k global_implicit_creep",
    ),
    BenchmarkSpec(
        identifier="creep_abaqus_constant_stress",
        capability="power_law_creep",
        level="finite_element",
        reference="knowledge/benchmarks/creep_abaqus_constant_stress.json",
        criterion=(
            "the global 3D time-hardening creep path retains the official held "
            "stress and approaches the published closed-form creep strain"
        ),
        automated_test=(
            "tests/test_p1_platform.py -k official_abaqus_constant_stress"
        ),
        status="external_verification",
    ),
    BenchmarkSpec(
        identifier="arrhenius_global_creep",
        capability="power_law_creep",
        level="finite_element",
        reference="knowledge/benchmarks/arrhenius_global_creep.json",
        criterion=(
            "a nonuniform finite-element temperature field is consumed at the "
            "creep quadrature identity and produces traceable nonuniform CEEQ"
        ),
        automated_test=(
            "tests/test_p1_platform.py::"
            "test_global_arrhenius_creep_consumes_nonuniform_temperature_field"
        ),
    ),
    BenchmarkSpec(
        identifier="thermo_creep_shared_material",
        capability="power_law_creep",
        level="finite_element_integration",
        reference="knowledge/benchmarks/thermo_creep_shared_material.json",
        criterion=(
            "one accepted transient temperature history drives Arrhenius rate, "
            "E(T), nu(T), thermal strain, restartable state, and work/energy "
            "evidence through the global creep step"
        ),
        automated_test=(
            "tests/test_p1_platform.py::"
            "test_transient_heat_history_drives_global_arrhenius_creep_component"
        ),
    ),
    BenchmarkSpec(
        identifier="creep_fatigue_assessment",
        capability="creep_fatigue_assessment",
        level="postprocessor",
        reference="knowledge/benchmarks/creep_fatigue_assessment.json",
        criterion=(
            "time-fraction damage preserves every rupture source and combines "
            "with an existing fatigue assessment only through an explicit "
            "source-identified interaction boundary"
        ),
        automated_test="tests/test_assessments.py",
    ),
    BenchmarkSpec(
        identifier="calibrated_strain_life_assessment",
        capability="strain_life_fatigue",
        level="postprocessor",
        reference="docs/strain_life_assessment.md",
        criterion=(
            "closed-form equal-exponent inversion, cycle/reversal convention, "
            "calibration-domain rejection, scalar half-cycle counting and "
            "source-preserving creep/fatigue composition"
        ),
        automated_test="tests/test_strain_life.py",
    ),
    BenchmarkSpec(
        identifier="creep_damage_material_paths",
        capability="creep_damage",
        level="material_point",
        reference="knowledge/benchmarks/creep_damage_material_paths.json",
        criterion=(
            "K-R exact updates are subdivision invariant, tensor flow is "
            "deviatoric, and modified-theta fitting recovers a synthetic curve"
        ),
        automated_test="tests/test_constitutive_models.py",
    ),
    BenchmarkSpec(
        identifier="creep_hot_wall_release",
        capability="creep_damage",
        level="workflow",
        reference="knowledge/benchmarks/creep_hot_wall_release.json",
        criterion=(
            "the reduced sequential FEM-to-material-point assessment "
            "reproduces versioned stress, rupture-time, and damage observables"
        ),
        automated_test=(
            "AGENTFEM_RELEASE_SMOKE=1 python "
            "examples/creep_hot_wall_assessment.py"
        ),
        status="release_regression",
    ),
    BenchmarkSpec(
        identifier="rainflow_miner_history",
        capability="stress_life_fatigue",
        level="postprocess",
        reference="rainflow cycle counting followed by Palmgren-Miner summation",
        criterion="counted cycles reproduce analytical repeated-cycle damage",
        automated_test="tests/test_constitutive_models.py::test_rainflow_history_to_miner_damage_and_goodman_correction",
    ),
    BenchmarkSpec(
        identifier="cyclic_cohesive_material_path",
        capability="cyclic_cohesive_fatigue",
        level="global_lifecycle_and_facet",
        reference=(
            "irreversible bilinear monotonic limit plus constant-extrema "
            "analytical cycle-block evolution"
        ),
        criterion=(
            "monotonic recovery is exact, sub-threshold cycles are inactive, "
            "closure cannot heal, cycle jump equals exact cycles at fixed "
            "extrema, global feedback triggers atomic cutback, restart retains "
            "bulk/interface/cycle state, named 3D interfaces share one solver "
            "mesh, and the facet consumer degrades force with nonnegative dissipation"
        ),
        automated_test=(
            "tests/test_fatigue_fracture.py; "
            "tests/test_global_cohesive_residual.py; "
            "tests/test_parallel_cohesive.py -k mixed_mode; "
            "tests/portable_mixed_cyclic_cohesive_driver.py"
        ),
        status="experimental_foundation",
        evidence=(
            "material_point",
            "finite_element",
            "failure_behavior",
            "mpi",
            "restart",
        ),
    ),
    BenchmarkSpec(
        identifier="external_mesh_named_sets",
        capability="external_mesh_interoperability",
        level="interface",
        reference="meshio cell blocks and named set conversion",
        criterion="volume and boundary memberships survive in XDMF tags and manifest",
        automated_test="tests/test_mesh_formats.py::test_conversion_can_preserve_boundary_sets_in_a_separate_xdmf",
    ),
    BenchmarkSpec(
        identifier="abaqus_equation_affine_reduction",
        capability="abaqus_periodic_equations",
        level="interface",
        reference="Abaqus/Standard first-term equation elimination",
        criterion=(
            "continued *EQUATION terms preserve source labels; chained affine "
            "relations reconstruct prescribed offsets exactly and cycles fail"
        ),
        automated_test="tests/test_abaqus_interop.py",
    ),
    BenchmarkSpec(
        identifier="abaqus_c3d10h_periodic_finite_deformation",
        capability="abaqus_periodic_equations",
        level="finite_element",
        reference="examples/abaqus_c3d10h_periodic_cell; 3D porous periodic cell",
        criterion=(
            "14,942 C3D10H nodes and 8,781 cells import directly; all 4,212 equations "
            "have zero mismatch; automatic increments reach the target with "
            "positive sampled J and recorded convergence evidence"
        ),
        automated_test=(
            "examples/abaqus_c3d10h_periodic_cell/case.py "
            "--displacement 0.20"
        ),
        status="manual_regression",
    ),
    BenchmarkSpec(
        identifier="modified_theta_curve_projection",
        capability="modified_theta_projection",
        level="curve_projection",
        reference="Evans, Wilshire and related theta-projection creep-curve formulations",
        criterion=(
            "a nonnegative modified-theta fit recovers a synthetic creep curve, "
            "its rate, and time-to-strain assessment"
        ),
        automated_test=(
            "tests/test_constitutive_models.py::"
            "test_modified_theta_projection_recovers_synthetic_creep_curve"
        ),
        evidence=("curve_projection", "failure_behavior"),
    ),
    BenchmarkSpec(
        identifier="mixed_mode_cohesive_foundation",
        capability="mixed_mode_cohesive_interface",
        level="material_point_and_global_facet",
        reference=(
            "docs/dynamic_cohesive_fracture_architecture.md#mixed-mode-interface"
        ),
        criterion=(
            "pure-mode fracture energies, BK/power interaction, analytical "
            "tangent, compression, restart, rigid-mode preflight, and serial/MPI "
            "facet assembly remain consistent"
        ),
        automated_test=(
            "tests/test_interfaces.py -k mixed_mode; "
            "tests/test_global_cohesive_residual.py -k mixed_mode; "
            "tests/test_parallel_cohesive.py -k mixed_mode"
        ),
        status="experimental_automated_foundation",
        evidence=(
            "material_point",
            "finite_element",
            "failure_behavior",
            "mpi",
            "restart",
        ),
    ),
    BenchmarkSpec(
        identifier="abaqus_user_material_bridge_contract",
        capability="abaqus_user_material_bridge",
        level="interface",
        reference="docs/abaqus_user_material_bridge.md",
        criterion=(
            "UMAT/UHYPER metadata, tensor conventions, state layout, and the "
            "non-executable migration boundary are explicit and validated"
        ),
        automated_test="tests/test_user_material.py",
        status="interface_contract",
        evidence=("interface", "failure_behavior"),
    ),
)


def list_benchmarks(*, capability: str | None = None) -> tuple[BenchmarkSpec, ...]:
    """Return all benchmarks or those for one capability."""

    if capability is None:
        return _BENCHMARKS
    selected = str(capability).lower().replace("-", "_")
    return tuple(item for item in _BENCHMARKS if item.capability == selected)


def benchmark(identifier: str) -> BenchmarkSpec:
    """Return one benchmark by stable identifier."""

    for item in _BENCHMARKS:
        if item.identifier == identifier:
            return item
    raise KeyError(
        f"Unknown benchmark {identifier!r}; "
        f"available={tuple(item.identifier for item in _BENCHMARKS)}."
    )
