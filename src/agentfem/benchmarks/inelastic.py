# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""External structural benchmarks for stateful inelastic solids.

The benchmark geometry is generated with NumPy/DOLFINx so the verification
path does not make Gmsh a mandatory runtime dependency.  The scientific
references remain external: the J2 problem follows the Comet-FEniCSx
plane-strain pressurised cylinder and the creep problem follows NAFEMS R0027
Test 7 as published in the Abaqus verification manual.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi

from mpi4py import MPI
import numpy as np

from .. import (
    constitutive,
    constraints,
    fields,
    mesh,
    models,
    solvers,
    steps,
    studies,
)


@dataclass(frozen=True)
class InelasticStructuralBenchmark:
    """Compact, rank-independent evidence from one structural benchmark."""

    name: str
    mpi_ranks: int
    quantities: dict[str, float]
    tolerances: dict[str, float]
    histories: dict[str, list[float]] = field(default_factory=dict)

    @property
    def acceptable(self) -> bool:
        return all(
            np.isfinite(self.quantities[name])
            and self.quantities[name] <= limit
            for name, limit in self.tolerances.items()
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "mpi_ranks": self.mpi_ranks,
            "acceptable": self.acceptable,
            "quantities": dict(self.quantities),
            "tolerances": dict(self.tolerances),
            "histories": {name: list(values) for name, values in self.histories.items()},
        }


def thick_cylinder_sector_mesh(
    *,
    inner_radius: float,
    outer_radius: float,
    thickness: float,
    radial_cells: int,
    angular_cells: int,
    cell_type: str = "tetrahedron",
    comm=MPI.COMM_WORLD,
):
    """Create a one-layer 3D quarter-cylinder benchmark mesh."""

    inner = float(inner_radius)
    outer = float(outer_radius)
    height = float(thickness)
    nr = int(radial_cells)
    nt = int(angular_cells)
    selected_cell = str(cell_type).strip().lower()
    if not 0.0 < inner < outer or height <= 0.0:
        raise ValueError("Cylinder radii and thickness must be positive with inner < outer.")
    if nr < 1 or nt < 2:
        raise ValueError("The cylinder sector needs radial_cells >= 1 and angular_cells >= 2.")
    if selected_cell not in {"tetrahedron", "hexahedron"}:
        raise ValueError("cell_type must be 'tetrahedron' or 'hexahedron'.")

    def cylindrical_coordinates(parameters):
        radius, angle, elevation = parameters
        return np.asarray((radius * np.cos(angle), radius * np.sin(angle), elevation))

    return mesh.mapped_grid(
        axes=(np.linspace(inner, outer, nr + 1),
              np.linspace(0.0, 0.5 * pi, nt + 1), (0.0, height)),
        mapping=cylindrical_coordinates, cell_type=selected_cell, comm=comm,
    )


def j2_plane_strain_first_yield_pressure(
    *, inner_radius: float, outer_radius: float, poisson: float, yield_stress: float
) -> float:
    """Lamé plane-strain pressure at first Mises yield on the inner wall."""

    inner = float(inner_radius)
    outer = float(outer_radius)
    denominator = outer**2 - inner**2
    a_per_pressure = inner**2 / denominator
    b_over_inner_squared = outer**2 / denominator
    sigma_r = a_per_pressure - b_over_inner_squared
    sigma_theta = a_per_pressure + b_over_inner_squared
    sigma_z = 2.0 * float(poisson) * a_per_pressure
    mises_per_pressure = np.sqrt(
        0.5
        * (
            (sigma_theta - sigma_r) ** 2
            + (sigma_z - sigma_r) ** 2
            + (sigma_theta - sigma_z) ** 2
        )
    )
    return float(yield_stress) / float(mises_per_pressure)


def _cylinder_model(
    *,
    domain,
    inner_radius: float,
    thickness: float,
    study,
    degree: int = 2,
    name: str,
):
    model = models.create(study=study, mesh=domain, name=name)
    displacement = model.field(fields.displacement(domain, degree=degree))
    tolerance = 1.0e-10 * max(1.0, abs(float(inner_radius)))
    inner = mesh.boundary_region(
        domain,
        lambda x: np.isclose(
            np.sqrt(x[0] ** 2 + x[1] ** 2),
            inner_radius,
            rtol=0.0,
            atol=tolerance,
        ),
        name="inner_wall",
        tag=1,
    )
    model.fix(
        displacement,
        on=mesh.face(domain, axis="x", value=0.0, name="x_symmetry", tag=2),
        component=0,
    )
    model.fix(
        displacement,
        on=mesh.face(domain, axis="y", value=0.0, name="y_symmetry", tag=3),
        component=1,
    )
    # This is a 3D extrusion of the published plane-strain cross-section.
    # Constrain every axial displacement dof, including P2 edge dofs in the
    # interior, rather than constraining only the two end faces.
    model.constraint(
        constraints.component_dirichlet(
            displacement,
            2,
            marker=lambda x: np.ones(x.shape[1], dtype=bool),
            name="plane_strain_uz",
        )
    )
    return model, displacement, inner


def _axisymmetric_cylinder_model(
    *,
    inner_radius: float,
    outer_radius: float,
    height: float,
    radial_cells: int,
    axial_cells: int,
    study,
    degree: int = 2,
    name: str,
    comm=MPI.COMM_WORLD,
):
    """Create an exact meridian-domain cylinder model with ``(u_r, u_z)``."""

    domain = mesh.rectangle(
        (inner_radius, 0.0),
        (outer_radius, height),
        (radial_cells, axial_cells),
        comm=comm,
        cell_type="quadrilateral",
    )
    model = models.create(study=study, mesh=domain, name=name)
    displacement = model.field(fields.displacement(domain, degree=degree))
    inner = mesh.face(
        domain,
        axis="x",
        value=inner_radius,
        name="inner_wall",
        tag=1,
    )
    model.constraint(constraints.axisymmetric_plane_strain(displacement))
    return model, displacement, inner


def j2_thick_cylinder_benchmark(
    *,
    comm=MPI.COMM_WORLD,
    radial_cells: int = 4,
    angular_cells: int = 8,
    axial_cells: int = 1,
    increments: int = 24,
    formulation: str = "three_dimensional_sector",
) -> InelasticStructuralBenchmark:
    """Run the Comet-FEniCSx thick-cylinder first-yield benchmark.

    The historical 3D sector remains the default to preserve its distributed
    Golden.  ``formulation="axisymmetric"`` independently exercises the same
    J2 return map and transaction through native meridian kinematics.
    """

    inner_radius, outer_radius, thickness = 1.0, 1.3, 0.1
    young, poisson, yield_stress = 70.0e3, 0.3, 250.0
    tangent_modulus = young / 100.0
    hardening = young * tangent_modulus / (young - tangent_modulus)
    normalized_formulation = str(formulation).strip().lower().replace("-", "_")
    if normalized_formulation == "axisymmetric":
        model, displacement, inner = _axisymmetric_cylinder_model(
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            height=thickness,
            radial_cells=radial_cells,
            axial_cells=axial_cells,
            study=studies.nonlinear_static(
                physics="solid_mechanics",
                dimension=2,
                assumption="axisymmetric",
            ),
            name="comet_j2_axisymmetric_thick_cylinder",
            comm=comm,
        )
        domain = model.mesh
    elif normalized_formulation == "three_dimensional_sector":
        domain = thick_cylinder_sector_mesh(
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            thickness=thickness,
            radial_cells=radial_cells,
            angular_cells=angular_cells,
            comm=comm,
        )
        model, displacement, inner = _cylinder_model(
            domain=domain,
            inner_radius=inner_radius,
            thickness=thickness,
            study=studies.nonlinear_static(
                physics="solid_mechanics",
                dimension=3,
            ),
            name="comet_j2_thick_cylinder",
        )
    else:
        raise ValueError(
            "formulation must be 'axisymmetric' or 'three_dimensional_sector'."
        )
    material = model.material(
        constitutive.J2LinearIsotropicHardening(
            young=young,
            poisson=poisson,
            yield_stress=yield_stress,
            hardening_modulus=hardening,
        )
    )
    analytical = j2_plane_strain_first_yield_pressure(
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        poisson=poisson,
        yield_stress=yield_stress,
    )
    # Cross first yield far enough to exercise the return mapping while
    # remaining below the pressure-controlled limit-load regime.
    target_pressure = 1.05 * analytical
    model.pressure(target_pressure, on=inner)
    step = model.step(
        target=displacement,
        material=material,
        constraints=model.constraints,
        incrementation=steps.fixed(increments),
        solver_options=solvers.newton(
            relative_tolerance=1.0e-8,
            absolute_tolerance=1.0e-9,
            maximum_iterations=30,
            line_search="backtracking",
            linear_solver=solvers.direct_solver(package="mumps"),
        ),
        progress=False,
        name="comet_j2_thick_cylinder",
    )
    result = step.solve_result()
    first_plastic = next(
        item for item in step.accepted_increments if item.plastic_points > 0
    )
    previous = max(
        (
            item.load_factor
            for item in step.accepted_increments
            if item.load_factor < first_plastic.load_factor
        ),
        default=0.0,
    )
    lower = previous * target_pressure
    upper = first_plastic.load_factor * target_pressure
    bracket_error = max(lower - analytical, analytical - upper, 0.0) / analytical
    bracket_width = (upper - lower) / analytical
    dofmap = step.solution.function_space.dofmap
    owned = int(dofmap.index_map.size_local) * int(dofmap.index_map_bs)
    local_displacement = step.solution.x.array[:owned].reshape(
        (-1, domain.geometry.dim)
    )
    maximum_displacement = float(
        comm.allreduce(
            np.max(np.linalg.norm(local_displacement, axis=1), initial=0.0),
            op=MPI.MAX,
        )
    )
    return InelasticStructuralBenchmark(
        name=(
            "comet_j2_axisymmetric_thick_cylinder_first_yield"
            if normalized_formulation == "axisymmetric"
            else "comet_j2_thick_cylinder_first_yield"
        ),
        mpi_ranks=comm.size,
        quantities={
            "yield_bracket_error": float(bracket_error),
            "yield_bracket_width": float(bracket_width),
            "maximum_equivalent_plastic_strain": float(
                result.quantity("maximum_equivalent_plastic_strain")
            ),
            "maximum_displacement": maximum_displacement,
            "final_residual_norm": float(step.accepted_increments[-1].residual_norm),
        },
        tolerances={
            "yield_bracket_error": 0.03,
            "yield_bracket_width": 0.08,
            "final_residual_norm": 1.0e-7,
        },
    )


def power_law_creep_cylinder_stress(
    radius,
    *,
    inner_radius: float,
    outer_radius: float,
    pressure: float,
    stress_exponent: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the NAFEMS R0027 Test 7 steady-state cylinder stresses.

    The solution is for an axisymmetric, plane-strain thick cylinder with a
    Mises secondary-creep law ``creep_rate = A * sigma**n``. It is independent
    of ``A`` once steady state is reached and is therefore a useful structural
    check of equilibrium, tensor flow, and global constitutive integration.
    """

    selected = np.asarray(radius, dtype=float)
    inner = float(inner_radius)
    outer = float(outer_radius)
    applied = float(pressure)
    exponent = float(stress_exponent)
    if not 0.0 < inner < outer:
        raise ValueError("Cylinder radii must satisfy 0 < inner_radius < outer_radius.")
    if applied <= 0.0 or exponent <= 0.0:
        raise ValueError("pressure and stress_exponent must be positive.")
    if (
        np.any(~np.isfinite(selected))
        or np.any(selected < inner)
        or np.any(selected > outer)
    ):
        raise ValueError("radius must remain inside the cylinder wall.")

    power = -2.0 / exponent
    radial_term = selected**power
    outer_term = outer**power
    denominator = inner**power - outer_term
    radial = -applied * (radial_term - outer_term) / denominator
    hoop = applied * (
        -(1.0 - 2.0 / exponent) * radial_term + outer_term
    ) / denominator
    axial = applied * (
        -(1.0 - 1.0 / exponent) * radial_term + outer_term
    ) / denominator
    return radial, hoop, axial


def creep_thick_cylinder_benchmark(
    *,
    comm=MPI.COMM_WORLD,
    radial_cells: int = 4,
    angular_cells: int = 8,
    axial_cells: int = 1,
    increments: int = 300,
    duration: float = 1000.0,
    creep_strain_error_tolerance: float = 5.0e-4,
    progress: object = False,
    formulation: str = "axisymmetric",
    observation_times=(),
    displacement_degree: int = 2,
    quadrature_degree: int | None = 2,
    minimum_increment_hours: float = 5.0e-4,
) -> InelasticStructuralBenchmark:
    """Run the NAFEMS R0027 Test 7 secondary-creep benchmark.

    The public reference is reproduced in the Abaqus verification manual as
    "Test 7: Axisymmetric -- pressurized cylinder, secondary creep". AgentFEM
    uses the native two-dimensional axisymmetric lowering by default.  The
    former one-layer three-dimensional quarter-sector route remains available
    as ``formulation="three_dimensional_sector"`` for formulation comparison.
    """

    inner_radius, outer_radius = 100.0, 200.0
    pressure, exponent = 200.0, 5.0
    selected_radial_cells = int(radial_cells)
    selected_angular_cells = int(angular_cells)
    selected_axial_cells = int(axial_cells)
    normalized_formulation = str(formulation).strip().lower().replace("-", "_")
    if normalized_formulation not in {"axisymmetric", "three_dimensional_sector"}:
        raise ValueError(
            "formulation must be 'axisymmetric' or 'three_dimensional_sector'."
        )
    if selected_radial_cells < 1 or selected_axial_cells < 1:
        raise ValueError("The creep cylinder requires positive radial and axial cells.")
    if normalized_formulation == "three_dimensional_sector" and selected_angular_cells < 2:
        raise ValueError("The 3D sector requires angular_cells >= 2.")
    # Plane strain is imposed kinematically at every axial displacement dof;
    # it does not require a vanishingly thin extrusion.  Keep one fixed 10 mm
    # domain through the refinement study: unlike the former 1 mm sliver it
    # avoids pathological aspect ratios on the target meshes, and unlike a
    # mesh-dependent thickness it preserves one physical convergence problem.
    thickness = 10.0
    selected_increments = int(increments)
    if selected_increments < 1:
        raise ValueError("increments must be a positive integer.")
    selected_duration = float(duration)
    if not np.isfinite(selected_duration) or selected_duration <= 0.0:
        raise ValueError("duration must be finite and positive.")
    selected_minimum = float(minimum_increment_hours)
    if not np.isfinite(selected_minimum) or not 0. < selected_minimum <= selected_duration:
        raise ValueError("minimum_increment_hours must be positive and no greater than duration.")
    stations = tuple(float(value) for value in observation_times)
    if any(not np.isfinite(value) or not 0. < value <= selected_duration for value in stations) or any(
        right <= left for left, right in zip(stations, stations[1:])
    ):
        raise ValueError("observation_times must increase strictly within (0, duration].")
    selected_creep_tolerance = float(creep_strain_error_tolerance)
    if (
        not np.isfinite(selected_creep_tolerance)
        or selected_creep_tolerance <= 0.0
    ):
        raise ValueError(
            "creep_strain_error_tolerance must be finite and positive."
        )
    if normalized_formulation == "axisymmetric":
        model, displacement, inner = _axisymmetric_cylinder_model(
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            height=thickness,
            radial_cells=selected_radial_cells,
            axial_cells=selected_axial_cells,
            study=studies.creep_solid(dimension=2, assumption="axisymmetric"),
            degree=displacement_degree,
            name="nafems_r0027_test_7_axisymmetric_creep_cylinder",
            comm=comm,
        )
        domain = model.mesh
    else:
        domain = thick_cylinder_sector_mesh(
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            thickness=thickness,
            radial_cells=selected_radial_cells,
            angular_cells=selected_angular_cells,
            cell_type="hexahedron",
            comm=comm,
        )
        model, displacement, inner = _cylinder_model(
            domain=domain,
            inner_radius=inner_radius,
            thickness=thickness,
            study=studies.creep_solid(),
            degree=displacement_degree,
            name="nafems_r0027_test_7_3d_creep_cylinder",
        )
    material = model.material(
        constitutive.isotropic_power_law(
            young=200.0e3,
            poisson=0.3,
            density=1.0,
            coefficient=3.125e-14,
            stress_exponent=exponent,
            reference_stress=1.0,
            reference_time=1.0,
            name="NAFEMS R0027 Test 7 secondary creep",
        )
    )
    model.pressure(pressure, on=inner)
    # Match the published two-step procedure: apply pressure elastically,
    # then hold it while creep redistributes the stress.  Two model registries
    # share the same live field because Study states physical analysis intent;
    # a creep Study must not pretend that its preload is linear static.
    preload_model = models.create(
        study=studies.static_solid(
            dimension=model.study.dimension,
            assumption=model.study.assumption,
        ),
        mesh=domain,
        name="nafems_r0027_elastic_preload",
    )
    preload_model.field(displacement)
    preload_model.material(material)
    for constraint in model.constraints:
        preload_model.constraint(constraint)
    for load in model.loads:
        preload_model.load(load)
    elastic_preload = preload_model.step(
        target=displacement,
        K=preload_model.stiffness(displacement, material),
        F=preload_model.external_force(displacement),
        constraints=preload_model.constraints,
        solver_options=solvers.direct_solver(package="mumps"),
        name="nafems_r0027_elastic_preload",
    )
    elastic_preload.solve()
    step = model.step(
        target=displacement,
        material=material,
        duration=selected_duration,
        # Preserve this benchmark's explicitly verified reduced integration.
        # Full integration locks for the very large accumulated isochoric
        # creep of this small-strain historical fixture. This is not the
        # generic Q2 default and must not be copied to unconstrained models.
        quadrature_degree=quadrature_degree,
        incrementation=steps.automatic(
            # The public NAFEMS/Abaqus deck uses 0.01 h initially, 5e-4 h as
            # the minimum, at most 40 accepted increments, and CETOL=5e-4.
            # Normalize the physical times because AgentFEM Step controls use
            # the interval 0..1; temporal accuracy is governed separately by
            # creep_strain_error_tolerance below.
            initial=min(1.0, 0.01 / selected_duration),
            minimum=min(
                min(1.0, 0.01 / selected_duration),
                selected_minimum / selected_duration,
            ),
            maximum=1.0,
            max_increments=selected_increments,
            max_cutbacks=20,
            cutback_factor=0.5,
            growth_factor=2.0,
            fast_iterations=6,
            slow_iterations=20,
        ),
        solver_options=solvers.newton(
            relative_tolerance=1.0e-8,
            # The force-residual norm is dimensional.  This floor remains
            # about 1e-8 of the benchmark load scale and prevents ever-smaller
            # cutbacks from demanding accuracy below assembly roundoff.
            absolute_tolerance=1.0e-3,
            maximum_iterations=30,
            line_search="backtracking",
            linear_solver=solvers.direct_solver(package="mumps"),
        ),
        creep_strain_error_tolerance=selected_creep_tolerance,
        progress=progress,
    )
    observations = []
    for time in stations:
        step.solve(until=time)
        observations.append(step.energy_history[-1])
    result = step.solve_result()

    return assess_creep_cylinder(step,result,domain=domain,radii=(inner_radius,outer_radius),
        pressure=pressure,exponent=exponent,formulation=normalized_formulation,
        displacement_degree=displacement_degree,minimum_increment_hours=selected_minimum,
        strain_error_tolerance=selected_creep_tolerance,observations=observations)


def assess_creep_cylinder(step,result,*,domain,radii,pressure,exponent,formulation,
                          displacement_degree,minimum_increment_hours,strain_error_tolerance,
                          observations=()):
    """Compare the solved stress at material points with the steady Norton cylinder."""
    inner_radius,outer_radius = radii
    normalized_formulation = formulation
    selected_minimum,selected_creep_tolerance = minimum_increment_hours,strain_error_tolerance
    comm = domain.comm

    # Compare the constitutive evidence where it actually lives.  A DG0 cell
    # average evaluated at the cell midpoint is useful for visualization but
    # adds a recovery error to a material-point verification problem.  The
    # benchmark therefore integrates the error directly at the same physical
    # quadrature points used by the creep update.
    stress = step.state.stress
    coordinates = stress.owned_physical_points.reshape((-1, domain.geometry.dim))
    weights = stress.owned_physical_weights()
    if normalized_formulation == "axisymmetric":
        radius = coordinates[:, 0]
        weights *= 2.0 * pi * radius
    else:
        radius = np.linalg.norm(coordinates[:, :2], axis=1)
    values = stress.owned_values.reshape((-1, 3, 3))

    if normalized_formulation == "axisymmetric":
        radial_stress = values[:, 0, 0]
        hoop_stress = values[:, 1, 1]
        axial_stress = values[:, 2, 2]
    else:
        radial_direction = np.column_stack(
            (
                coordinates[:, 0] / radius,
                coordinates[:, 1] / radius,
                np.zeros(len(radius)),
            )
        )
        hoop_direction = np.column_stack(
            (
                -coordinates[:, 1] / radius,
                coordinates[:, 0] / radius,
                np.zeros(len(radius)),
            )
        )
        radial_stress = np.einsum(
            "ci,cij,cj->c", radial_direction, values, radial_direction
        )
        hoop_stress = np.einsum(
            "ci,cij,cj->c", hoop_direction, values, hoop_direction
        )
        axial_stress = values[:, 2, 2]
    exact = power_law_creep_cylinder_stress(
        radius,
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        pressure=pressure,
        stress_exponent=exponent,
    )

    def global_relative_l2(actual: np.ndarray, expected: np.ndarray) -> float:
        numerator = comm.allreduce(
            float(np.sum(weights * (actual - expected) ** 2)), op=MPI.SUM
        )
        denominator = comm.allreduce(
            float(np.sum(weights * expected**2)), op=MPI.SUM
        )
        return float(np.sqrt(numerator / denominator))

    final_increment = step.accepted_increments[-1]
    quantities = {
        "radial_stress_relative_l2": global_relative_l2(radial_stress, exact[0]),
        "hoop_stress_relative_l2": global_relative_l2(hoop_stress, exact[1]),
        "axial_stress_relative_l2": global_relative_l2(axial_stress, exact[2]),
        "maximum_equivalent_creep_strain": float(
            result.quantity("maximum_equivalent_creep_strain")
        ),
        "final_residual_norm": float(step.accepted_increments[-1].residual_norm),
        "final_relative_residual": float(
            final_increment.residual_norm
            / max(final_increment.initial_residual_norm, np.finfo(float).tiny)
        ),
        "accepted_increment_count": float(len(step.accepted_increments)),
        "attempt_count": float(len(step.attempted_increments)),
        "maximum_creep_strain_error_estimate": float(
            max(
                item.creep_strain_error_estimate
                for item in step.accepted_increments
            )
        ),
        "formulation_axisymmetric": float(
            normalized_formulation == "axisymmetric"
        ),
        "displacement_degree": float(displacement_degree),
        "quadrature_degree": float(step.state.degree),
        "minimum_increment_hours": selected_minimum,
    }
    stress_tolerance = (
        5.0e-3 if normalized_formulation == "axisymmetric" else 8.0e-2
    )
    return InelasticStructuralBenchmark(
        name="nafems_r0027_test_7_secondary_creep",
        mpi_ranks=comm.size,
        quantities=quantities,
        histories={
            "observation_time_hour": [float(item.time) for item in observations],
            "observation_elastic_energy_N_mm": [float(item.elastic_strain_energy) for item in observations],
            "observation_creep_dissipation_N_mm": [float(item.creep_dissipation) for item in observations],
            "time_hour": [float(item.time) for item in step.energy_history],
            "elastic_strain_energy_N_mm": [float(item.elastic_strain_energy) for item in step.energy_history],
            "creep_dissipation_N_mm": [float(item.creep_dissipation) for item in step.energy_history],
        },
        tolerances={
            "radial_stress_relative_l2": stress_tolerance,
            "hoop_stress_relative_l2": stress_tolerance,
            "axial_stress_relative_l2": stress_tolerance,
            "final_relative_residual": 2.0e-8,
            "maximum_creep_strain_error_estimate": selected_creep_tolerance,
        },
    )


__all__ = [
    "creep_thick_cylinder_benchmark",
    "InelasticStructuralBenchmark",
    "j2_plane_strain_first_yield_pressure",
    "j2_thick_cylinder_benchmark",
    "power_law_creep_cylinder_stress",
    "thick_cylinder_sector_mesh",
]
