# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Solid-mechanics solution procedures."""

from importlib import import_module as _import_module

# Preserve public discovery order. Geometry and material helpers must not
# load unrelated nonlinear solvers or require their optional dependencies.
_DOCUMENTED_REEXPORTS = {
    "ConformingElasticity": "conforming",
    "displacement_controlled_response": "path_response",
    "load_controlled_response": "path_response",
    "periodic_elasticity": "homogenization",
    "apparent_poisson_ratio": "homogenization",
    "elastic_engineering_properties": "homogenization",
    "CreepEnergyFrame": "creep",
    "CreepIncrementInfo": "creep",
    "CreepPathInfo": "creep",
    "DirectHarmonicStep": "harmonic",
    "DirectHarmonicSweepStep": "harmonic",
    "DirectorShellKinematics": "shell",
    "FiberCurveKinematics": "shell",
    "ReconstructedFiberCurvature": "shell",
    "RotationFreeEdgeBoundarySemantics": "shell",
    "FibrousShellCompatibilityExpressions": "shell",
    "FibrousShellKinematicsExpressions": "shell",
    "ImplicitCreepStep": "creep",
    "ExperimentalFiniteStrainPlasticityStep": "finite_strain_plasticity",
    "FiniteStrainJ2AffineTransaction": "finite_strain_plasticity",
    "FiniteStrainJ2StateTransaction": "finite_strain_plasticity",
    "FiniteStrainJ2StandardProblem": "finite_strain_plasticity",
    "FiniteStrainPlasticityIncrementInfo": "finite_strain_plasticity",
    "FiniteStrainPlasticityPathInfo": "finite_strain_plasticity",
    "J2IncrementInfo": "plasticity",
    "J2LoadPathInfo": "plasticity",
    "J2PlasticityStep": "plasticity",
    "SmallStrainMaterialIncrementInfo": "small_strain_material",
    "SmallStrainMaterialPathInfo": "small_strain_material",
    "SmallStrainMaterialStep": "small_strain_material",
    "FiniteStrainMaterialStep": "finite_strain_material",
    "HarmonicViscoelasticStep": "viscoelasticity",
    "ModalAnalysisStep": "modal",
    "QuasistaticViscoelasticStep": "viscoelasticity",
    "ViscoelasticEnergyFrame": "viscoelasticity",
    "ViscoelasticIncrementInfo": "viscoelasticity",
    "ViscoelasticPathInfo": "viscoelasticity",
    "ViscoelasticQuadratureState": "viscoelasticity",
    "implicit_creep_step": "creep",
    "experimental_finite_strain_j2_step": "finite_strain_plasticity",
    "finite_strain_j2_affine_problem": "finite_strain_plasticity",
    "finite_strain_j2_mixed_affine_problem": "finite_strain_plasticity",
    "finite_strain_j2_standard_problem": "finite_strain_plasticity",
    "direct_harmonic_step": "harmonic",
    "harmonic_frequency_sweep_step": "harmonic",
    "harmonic_viscoelastic_step": "viscoelasticity",
    "j2_plasticity_step": "plasticity",
    "small_strain_material_step": "small_strain_material",
    "director_shell_kinematics": "shell",
    "fiber_curve_kinematics": "shell",
    "reconstruct_fiber_curvature": "shell",
    "rotation_free_edge_boundary": "shell",
    "fibrous_shell_compatibility_ufl": "shell",
    "fibrous_shell_kinematics_ufl": "shell",
    "surface_deformation_gradient": "shell",
    "quasistatic_viscoelastic_step": "viscoelasticity",
}
__all__ = list(_DOCUMENTED_REEXPORTS)
_MODULES = frozenset(_DOCUMENTED_REEXPORTS.values()) | {"generalized_section"}


def __getattr__(name: str):
    if name in _DOCUMENTED_REEXPORTS:
        value = getattr(_import_module(f".{_DOCUMENTED_REEXPORTS[name]}", __name__), name)
    elif name in _MODULES:
        value = _import_module(f".{name}", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _MODULES | _DOCUMENTED_REEXPORTS.keys())
