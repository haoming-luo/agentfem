# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Reusable verification obligations and benchmark metadata."""

from importlib import import_module as _import_module

# Looking up a benchmark is a metadata operation, not a request to start MPI.
# Keep the existing public names and their discovery order.
_LAZY_EXPORTS = {
    "thermal_cylinder_benchmark": "thermal_cylinder",
    "BenchmarkSpec": "registry",
    "CapabilityEvidence": "evidence",
    "GoldenBenchmark": "golden",
    "GoldenQuantity": "golden",
    "AxisymmetricRatchetingCrosscheck": "cyclic_plasticity",
    "CyclicPlasticityBenchmark": "cyclic_plasticity",
    "RatchetingPathComparison": "cyclic_plasticity",
    "DigitizedRatchetingCurve": "ratcheting_structure",
    "ShoulderedRatchetingAccuracy": "ratcheting_structure",
    "ShoulderedRatchetingAssessment": "ratcheting_structure",
    "ShoulderedRatchetingConvergence": "ratcheting_structure",
    "ShoulderedRatchetingFullReference": "ratcheting_structure",
    "abaqus_316_steel_ratcheting_path_comparison": "cyclic_plasticity",
    "axisymmetric_chaboche_ratcheting_crosscheck": "cyclic_plasticity",
    "simulia_316_experimental_ratcheting_curve": "ratcheting_structure",
    "certify_simulia_316_shouldered_ratcheting_accuracy": "ratcheting_structure",
    "certify_simulia_316_shouldered_ratcheting_convergence": "ratcheting_structure",
    "certify_simulia_316_shouldered_ratcheting_full_reference": "ratcheting_structure",
    "simulia_316_shouldered_ratcheting_benchmark": "ratcheting_structure",
    "simulia_316_shouldered_specimen_mesh": "ratcheting_structure",
    "verify_simulia_ratcheting_input": "ratcheting_structure",
    "DCBCohesivePropagationCertificate": "delamination_fem",
    "DCBCohesivePropagationCurve": "delamination_fem",
    "DCBCohesivePropagationPoint": "delamination_fem",
    "DCBCohesivePropagationStudy": "delamination_fem",
    "DCBComplianceConvergenceCertificate": "delamination_fem",
    "DCBFiniteElementCurve": "delamination_fem",
    "DCBFiniteElementConvergenceStudy": "delamination_fem",
    "DCBFiniteElementPoint": "delamination_fem",
    "ENFCohesivePropagationCertificate": "enf_fem",
    "ENFCohesivePropagationCurve": "enf_fem",
    "ENFCohesivePropagationPoint": "enf_fem",
    "ENFCohesivePropagationStudy": "enf_fem",
    "ENFComplianceConvergenceCertificate": "enf_fem",
    "ENFFiniteElementConvergenceStudy": "enf_fem",
    "ENFFiniteElementCurve": "enf_fem",
    "ENFFiniteElementPoint": "enf_fem",
    "DelaminationBenchmarkAssessment": "mixed_mode",
    "DelaminationBenchmarkSpec": "mixed_mode",
    "DelaminationConvergenceCertificate": "mixed_mode",
    "DelaminationEnergyReleaseCurve": "mixed_mode",
    "MixedModeBendingComparison": "mixed_mode",
    "MixedModeBendingCurve": "mixed_mode",
    "MMBComplianceCertificate": "mmb_fem",
    "MMBCohesivePropagationCertificate": "mmb_fem",
    "MMBCohesivePropagationCurve": "mmb_fem",
    "MMBCohesivePropagationPoint": "mmb_fem",
    "MMBFiniteElementCurve": "mmb_fem",
    "MMBFiniteElementPoint": "mmb_fem",
    "MMBModePartitionCertificate": "mmb_fem",
    "benchmark": "registry",
    "abaqus_ofhc_copper_cyclic_benchmark": "cyclic_plasticity",
    "audit_capability_evidence": "evidence",
    "capability_evidence": "evidence",
    "golden_benchmark": "golden",
    "WaveArrivalBenchmark": "dynamic_fracture",
    "CohesiveEnergyBenchmark": "dynamic_fracture",
    "ClassicalCrackBenchmark": "dynamic_fracture",
    "ThinThreeDimensionalCrossCheck": "dynamic_fracture",
    "WeakInterfaceTransitionBenchmark": "dynamic_fracture",
    "WeakInterfaceTransitionSuite": "dynamic_fracture",
    "WeakInterfaceConvergenceStudy": "dynamic_fracture",
    "InelasticStructuralBenchmark": "inelastic",
    "Elasticity3DBenchmark": "elasticity_3d",
    "ForcedVibrationBenchmark": "forced_vibration",
    "ForcedVibrationConvergenceCertificate": "forced_vibration",
    "CenterCrackLEFMBenchmark": "lefm",
    "FiniteSlidingContactAssessment": "contact_sliding",
    "FiniteSlidingContactReference": "contact_sliding",
    "FiniteSlidingSolidBridge": "contact_sliding",
    "FiniteSlidingSolidRefinement": "contact_sliding",
    "center_crack_lefm_mesh": "lefm",
    "center_crack_mode_i_benchmark": "lefm",
    "abaqus_explicit_finite_sliding_reference": "contact_sliding",
    "assess_finite_sliding_contact": "contact_sliding",
    "finite_sliding_solid_protocol_bridge": "contact_sliding",
    "finite_sliding_solid_protocol_refinement": "contact_sliding",
    "creep_thick_cylinder_benchmark": "inelastic",
    "certify_nafems_r0016_test5h_spatial_convergence": "forced_vibration",
    "classical_cohesive_crack": "dynamic_fracture",
    "assess_delamination_benchmark": "mixed_mode",
    "beam_theory_energy_release_curve": "mixed_mode",
    "cohesive_energy_balance": "dynamic_fracture",
    "compare_mixed_mode_bending_curves": "mixed_mode",
    "compliance_energy_release_curve": "mixed_mode",
    "certify_delamination_convergence": "mixed_mode",
    "certify_dcb_cohesive_propagation": "delamination_fem",
    "certify_dcb_compliance_convergence": "delamination_fem",
    "certify_enf_cohesive_propagation": "enf_fem",
    "certify_enf_compliance_convergence": "enf_fem",
    "dcb_beam_compliance": "mixed_mode",
    "dcb_cohesive_propagation_convergence": "delamination_fem",
    "dcb_cohesive_propagation_curve": "delamination_fem",
    "dcb_finite_element_convergence": "delamination_fem",
    "dcb_finite_element_curve": "delamination_fem",
    "delamination_benchmark_spec": "mixed_mode",
    "enf_beam_compliance": "mixed_mode",
    "mmb_beam_energy_release_curve": "mixed_mode",
    "nasa_cr_2012_mmb_80_reference": "mixed_mode",
    "certify_mmb_compliance": "mmb_fem",
    "certify_mmb_cohesive_propagation": "mmb_fem",
    "certify_mmb_mode_partition": "mmb_fem",
    "mmb_cohesive_propagation_curve": "mmb_fem",
    "mmb_finite_element_curve": "mmb_fem",
    "enf_cohesive_propagation_convergence": "enf_fem",
    "enf_cohesive_propagation_curve": "enf_fem",
    "enf_finite_element_convergence": "enf_fem",
    "enf_finite_element_curve": "enf_fem",
    "finite_strain_wave_arrival": "dynamic_fracture",
    "jmps_weak_interface_transition_v4": "dynamic_fracture",
    "jmps_weak_interface_convergence_v4": "dynamic_fracture",
    "j2_plane_strain_first_yield_pressure": "inelastic",
    "j2_thick_cylinder_benchmark": "inelastic",
    "plane_stress_thin_3d_crosscheck": "dynamic_fracture",
    "prestressed_weak_interface_separation": "dynamic_fracture",
    "thick_cylinder_sector_mesh": "inelastic",
    "nafems_le10_3d_benchmark": "elasticity_3d",
    "nafems_le10_mesh": "elasticity_3d",
    "nafems_r0016_test5h_benchmark": "forced_vibration",
    "nafems_r0016_test5h_spatial_convergence": "forced_vibration",
    "list_benchmarks": "registry",
}
__all__ = list(_LAZY_EXPORTS)
_MODULES = frozenset(_LAZY_EXPORTS.values())


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        value = getattr(_import_module(f".{_LAZY_EXPORTS[name]}", __name__), name)
    elif name == "power_law_creep_cylinder_stress":
        # Historically importable by name, but not part of star imports.
        value = getattr(_import_module(".inelastic", __name__), name)
    elif name in _MODULES:
        value = _import_module(f".{name}", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _MODULES | _LAZY_EXPORTS.keys() | {"power_law_creep_cylinder_stress"})
