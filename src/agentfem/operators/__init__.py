# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Engineering-level finite-element operators.

This package gives users K/M/C/F language while keeping weak forms available in
``agentfem.forms`` and low-level assembly in ``agentfem.assembly``.
"""

from .geometric import geometric_stiffness, shell_geometric_stiffness
from ._nodal_block import scalar_nodal_block
from .planar_beam import PlanarBeam
from .beam import (axial_member_operator, timoshenko_beam_operator, timoshenko_mass_operator,
                   euler_bernoulli_beam_operator, euler_bernoulli_mass_operator,
                   beam_geometric_stiffness)
from .plate import reissner_mindlin_plate_operator, plate_mass_operator
from .pipe import PlanarPipe, planar_frame_operator, planar_frame_load
from ._linear_shell import (dkt_curvature, dkt_pressure, laminated_shell_operator,
                            shell_drilling_operator, shell_pressure,
                            linear_shell_operator, linear_shell_mass_operator)
from ._solid_shell import solid_shell_stiffness
from ._elastic_joint import elastic_joint
from .line_shell import line_shell_operator, line_shell_load
from ._plastic_shell import plastic_shell
from . import elasticity
from ._plane_projection import projected_dilatation
from .core import (
    LumpedMassOperator,
    NonlinearOperatorContribution,
    OperatorForm,
    action,
    assemble_matrix,
    assemble_vector,
    bilinear_form,
    body_force_vector,
    boundary_load_vector,
    boundary_force_vector,
    boundary_model_vector,
    capacity_operator,
    combine,
    compile_form,
    conduction_operator,
    damping_operator,
    dual_product,
    diffusion_operator,
    force_vector,
    form_arity,
    from_ufl,
    flux_vector,
    heat_capacity_operator,
    heat_capacity_vector,
    heat_conduction_operator,
    heat_source_vector,
    inertial_force_vector,
    load_vector,
    lumped_mass,
    lumped_operator,
    mass_action_vector,
    mass_operator,
    linearize,
    residual_operator,
    rayleigh_damping,
    robin_operator,
    robin_source_vector,
    scale,
    source_vector,
    quadratic_form,
    xtmx,
    xtmy,
)
from ._director import director_shell
from .dispatch import stiffness
from .cell_gradient import CellGradientEnergyOperator, cell_gradient_energy
from .cell_transfer import (
    CellAverageGradientOperator,
    ConvectedCellFiberIncrement,
    ConvectedCellFiberKinematics,
    ConvectedCellFiberOperator,
    cell_average_gradient,
    convected_cell_fiber,
)
from .displacement_fiber_bending import (
    DisplacementFiberBendingOperator,
    displacement_fiber_bending,
)
from .fiber_bending import (
    FiberDirectionBendingIncrement,
    FiberDirectionBendingOperator,
    FiberDirectionBendingResponse,
    fiber_direction_bending,
)
from .elasticity import (
    elastic_stiffness,
    mixed_elastic_stiffness,
    internal_force_vector,
    stress_work_vector,
    stiffness_operator,
    thermal_expansion_vector,
    eigenstrain_vector,
)
from .flow import (
    convective_momentum_operator,
    incompressibility_operator,
    pressure_coupling_operator,
    viscous_flow_operator,
)
from .fourth_order import auxiliary_laplacian_boundary, split_laplacian_operator
from .harmonic import DirectHarmonicSystem, direct_harmonic_system
from .identity import mesh_executable_identity, meshtags_executable_identity
from .system import (
    FirstOrderSystem,
    LinearSystem,
    SecondOrderSystem,
    first_order_system,
    linear_system,
    second_order_system,
)
from .transport import (
    advection_operator,
    as_velocity,
    burgers_convection_operator,
    intrinsic_time_scale,
    reaction_expression,
    streamline_upwind_operator,
    transient_transport_forms,
)
from .thermoelastic import thermoelastic_heat_source
from .thermal import ThermalShell, heat_power, nodal_heat_source, orthotropic_conduction
from .poroelastic import Biot

assemble_lumped_mass = lumped_mass
assemble_lumped_operator = lumped_operator

__all__ = [
    "scalar_nodal_block",
    "elastic_joint",
    "solid_shell_stiffness",
    "linear_shell_operator",
    "linear_shell_mass_operator",
    "laminated_shell_operator",
    "dkt_pressure",
    "shell_pressure",
    "shell_drilling_operator",
    "dkt_curvature",
    "line_shell_operator", "line_shell_load",
    "reissner_mindlin_plate_operator",
    "plate_mass_operator",
    "axial_member_operator",
    "timoshenko_beam_operator",
    "timoshenko_mass_operator",
    "euler_bernoulli_beam_operator",
    "euler_bernoulli_mass_operator",
    "beam_geometric_stiffness",
    "PlanarBeam",
    "PlanarPipe",
    "planar_frame_operator",
    "planar_frame_load",
    "geometric_stiffness",
    "shell_geometric_stiffness",
    "LumpedMassOperator",
    "CellGradientEnergyOperator",
    "CellAverageGradientOperator",
    "ConvectedCellFiberIncrement",
    "ConvectedCellFiberKinematics",
    "ConvectedCellFiberOperator",
    "FiberDirectionBendingOperator",
    "FiberDirectionBendingResponse",
    "LinearSystem",
    "FirstOrderSystem",
    "OperatorForm",
    "SecondOrderSystem",
    "DirectHarmonicSystem",
    "action",
    "advection_operator",
    "auxiliary_laplacian_boundary",
    "as_velocity",
    "burgers_convection_operator",
    "assemble_lumped_mass",
    "assemble_lumped_operator",
    "assemble_matrix",
    "assemble_vector",
    "bilinear_form",
    "body_force_vector",
    "boundary_load_vector",
    "boundary_force_vector",
    "boundary_model_vector",
    "capacity_operator",
    "cell_gradient_energy",
    "cell_average_gradient",
    "convected_cell_fiber",
    "DisplacementFiberBendingOperator",
    "displacement_fiber_bending",
    "combine",
    "compile_form",
    "conduction_operator",
    "convective_momentum_operator",
    "damping_operator",
    "dual_product",
    "diffusion_operator",
    "direct_harmonic_system",
    "elastic_stiffness",
    "mixed_elastic_stiffness",
    "projected_dilatation",
    "elasticity",
    "force_vector",
    "fiber_direction_bending",
    "FiberDirectionBendingIncrement",
    "form_arity",
    "from_ufl",
    "flux_vector",
    "heat_capacity_operator",
    "heat_capacity_vector",
    "heat_conduction_operator",
    "heat_source_vector",
    "inertial_force_vector",
    "internal_force_vector",
    "stress_work_vector",
    "incompressibility_operator",
    "intrinsic_time_scale",
    "linear_system",
    "first_order_system",
    "second_order_system",
    "linearize",
    "plastic_shell",
    "director_shell",
    "load_vector",
    "lumped_mass",
    "lumped_operator",
    "mass_action_vector",
    "mass_operator",
    "mesh_executable_identity",
    "meshtags_executable_identity",
    "NonlinearOperatorContribution",
    "pressure_coupling_operator",
    "residual_operator",
    "rayleigh_damping",
    "reaction_expression",
    "robin_operator",
    "robin_source_vector",
    "scale",
    "source_vector",
    "stiffness",
    "stiffness_operator",
    "streamline_upwind_operator",
    "transient_transport_forms",
    "split_laplacian_operator",
    "thermal_expansion_vector",
    "thermoelastic_heat_source",
    "ThermalShell",
    "Biot",
    "heat_power",
    "nodal_heat_source",
    "orthotropic_conduction",
    "eigenstrain_vector",
    "viscous_flow_operator",
    "quadratic_form",
    "xtmx",
    "xtmy",
]
