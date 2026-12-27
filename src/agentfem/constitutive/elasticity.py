# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Linear-elastic constitutive relations."""

from __future__ import annotations

import numpy as np
import ufl

from agentfem import fields as field_api
from agentfem import _axisymmetric
from agentfem.materials.properties import (
    ElasticAnisotropic2DProperties,
    ElasticAnisotropic3DProperties,
    ElasticIsotropicProperties,
    ThermoElasticIsotropicProperties,
    TemperatureDependentThermoElasticProperties,
)


def _constant_stiffness_matrix_3d(properties):
    """Numeric fixed-frame elasticity in 11,22,33,23,13,12 engineering order.

    This constitutive mapping is independent of element integration policy.
    Temperature-dependent and history-dependent laws require their own update.
    """
    frame = getattr(properties, "orientation", None)
    if frame is not None and frame.evolution != "fixed":
        raise NotImplementedError("Constant elasticity requires fixed material orientation.")
    raw = getattr(properties, "material", properties)
    if type(raw) is ElasticIsotropicProperties:
        e, nu = float(raw.young), float(raw.poisson)
        mu = e / (2 * (1 + nu))
        lame = e * nu / ((1 + nu) * (1 - 2 * nu))
        matrix = np.diag([2 * mu] * 3 + [mu] * 3)
        matrix[:3, :3] += lame
    elif type(raw) is ElasticAnisotropic3DProperties:
        matrix = np.asarray(raw.stiffness_voigt, dtype=float)
    else:
        raise TypeError("Expected constant 3D elastic material properties.")
    if frame is None:
        return matrix
    basis = np.asarray(frame.basis, dtype=float)
    result = np.empty((6, 6))
    order = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    for column, (i, j) in enumerate(order):
        strain = np.zeros((3, 3))
        strain[i, j] = strain[j, i] = 1 if i == j else 0.5
        local = basis.T @ strain @ basis
        vector = np.array([local[a, b] * (1 if a == b else 2) for a, b in order])
        stress = matrix @ vector
        tensor = stress[np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])]
        global_stress = basis @ tensor @ basis.T
        result[:, column] = [global_stress[a, b] for a, b in order]
    return result


def strain(displacement, *, study=None):
    """Small-strain tensor for Cartesian or declared axisymmetric kinematics."""

    displacement = field_api.unwrap(displacement)
    if _axisymmetric.is_axisymmetric(study):
        return _axisymmetric.strain(displacement)
    return ufl.sym(ufl.grad(displacement))


def embedded_strain(displacement, *, study=None):
    """Three-dimensional input and virtual strain for a 3-D material law.

    The planar 33 entry is zero for plane strain. For plane stress this is
    the *in-plane part only*: the material driver solves its local 33 constraint.
    Cartesian 3D and revolved (r, theta, z) tensors are already complete.
    """
    eps = strain(displacement, study=study)
    if eps.ufl_shape == (3, 3):
        return eps
    if eps.ufl_shape != (2, 2) or getattr(study, "assumption", None) not in (
        "plane_strain", "plane_stress"
    ):
        raise ValueError("Embedding requires 3D, axisymmetry or an explicit planar assumption.")
    return ufl.as_tensor(((eps[0, 0], eps[0, 1], 0.),
                          (eps[1, 0], eps[1, 1], 0.),
                          (0., 0., 0.)))


def engineering_strain_voigt_2d(displacement):
    """2D engineering-strain Voigt vector: [eps_xx, eps_yy, gamma_xy]."""

    displacement = field_api.unwrap(displacement)
    eps = strain(displacement)
    return ufl.as_vector([eps[0, 0], eps[1, 1], 2.0 * eps[0, 1]])


def stress_voigt_to_tensor_2d(stress_voigt):
    """Convert [sig_xx, sig_yy, sig_xy] to a 2D symmetric stress tensor."""

    return ufl.as_tensor(
        [
            [stress_voigt[0], stress_voigt[2]],
            [stress_voigt[2], stress_voigt[1]],
        ]
    )


def engineering_strain_voigt_3d_from_tensor(eps):
    """3D engineering strain in ``11,22,33,23,13,12`` order."""

    return ufl.as_vector(
        [
            eps[0, 0],
            eps[1, 1],
            eps[2, 2],
            2.0 * eps[1, 2],
            2.0 * eps[0, 2],
            2.0 * eps[0, 1],
        ]
    )


def stress_voigt_to_tensor_3d(stress_voigt):
    """Convert ``11,22,33,23,13,12`` stress components to a tensor."""

    return ufl.as_tensor(
        [
            [stress_voigt[0], stress_voigt[5], stress_voigt[4]],
            [stress_voigt[5], stress_voigt[1], stress_voigt[3]],
            [stress_voigt[4], stress_voigt[3], stress_voigt[2]],
        ]
    )


def isotropic_pressure_wave_speed(
    young: float, poisson: float, density: float
) -> float:
    """Longitudinal wave speed for a 3D isotropic elastic solid."""

    numerator = (1.0 - poisson) * young
    denominator = (1.0 + poisson) * (1.0 - 2.0 * poisson)
    return float(np.sqrt((numerator / denominator) / density))


def isotropic_shear_wave_speed(young: float, poisson: float, density: float) -> float:
    """Shear wave speed for an isotropic elastic solid."""

    mu = young / (2.0 * (1.0 + poisson))
    return float(np.sqrt(mu / density))


def estimate_elastic_wave_speeds(material) -> tuple[float, float]:
    """Return approximate ``(pressure_speed, shear_speed)`` for a material.

    For anisotropic materials this is a conservative scalar estimate, not a
    direction-dependent Christoffel analysis.
    """

    if isinstance(material, ElasticIsotropicProperties):
        return material.pressure_wave_speed, material.shear_wave_speed
    if isinstance(
        material, (ElasticAnisotropic2DProperties, ElasticAnisotropic3DProperties)
    ):
        return material.pressure_wave_speed, material.shear_wave_speed
    if hasattr(material, "pressure_wave_speed"):
        pressure = float(material.pressure_wave_speed)
        shear = float(getattr(material, "shear_wave_speed", pressure / np.sqrt(3.0)))
        return pressure, shear
    raise TypeError(
        "material does not provide enough elastic data to estimate wave speeds."
    )


def isotropic_stress(
    displacement,
    properties: ElasticIsotropicProperties,
    *,
    study=None,
    temperature=None,
):
    """Small-strain isotropic stress, ``sigma(u)``.

    Without a study, this uses the classical isotropic relation in the
    displacement field's geometric dimension. With a 2D solid-mechanics study,
    the study assumption selects plane strain or plane stress.
    """

    displacement = field_api.unwrap(displacement)
    if study is not None:
        _require_elastic_study_supported(study)
        if _axisymmetric.is_axisymmetric(study):
            eps = strain(displacement, study=study)
            young, poisson = _elastic_coefficients(properties, temperature, eps)
            lambda_ = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
            mu = young / (2.0 * (1.0 + poisson))
            return lambda_ * ufl.tr(eps) * ufl.Identity(3) + 2.0 * mu * eps
        if study.dimension == 2 and study.assumption == "plane_stress":
            return isotropic_plane_stress_2d(
                displacement, properties, temperature=temperature
            )
        if study.dimension == 2 and study.assumption == "plane_strain":
            return isotropic_plane_strain_2d(
                displacement, properties, temperature=temperature
            )

    eps = strain(displacement)
    young, poisson = _elastic_coefficients(properties, temperature, eps)
    lambda_ = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    mu = young / (2.0 * (1.0 + poisson))
    return lambda_ * ufl.tr(eps) * ufl.Identity(len(displacement)) + 2.0 * mu * eps


def thermal_strain(temperature, properties, *, dimension: int):
    """Return isotropic free thermal strain ``alpha (T-T_ref) I``."""

    selected = field_api.unwrap(temperature)
    return _thermal_dilatation(selected, properties) * ufl.Identity(int(dimension))


def _thermal_dilatation(selected, properties):
    from ..backends._coefficients import live_scalars
    alpha = _coefficient(properties, "thermal_expansion", selected)
    reference = properties.reference_temperature
    if isinstance(alpha, (int, float, np.number)) and hasattr(selected, "ufl_shape"):
        alpha, reference = live_scalars(selected, alpha, reference)
    return alpha * (selected - reference)


def thermoelastic_stress(displacement, temperature, properties, *, study=None):
    """Small-strain isotropic stress including thermal eigenstrain.

    Plane strain retains the constrained out-of-plane thermal strain in the
    three-dimensional trace. Plane stress uses the reduced in-plane law. This
    compatibility entry point composes the same elastic and eigenstress
    mappings used by Model/Operator lowering, so there is only one numerical
    definition of thermoelastic stress.
    """

    displacement = field_api.unwrap(displacement)
    selected_temperature = field_api.unwrap(temperature)
    if study is not None:
        _require_elastic_study_supported(study)
    dimension = int(len(displacement))
    return isotropic_stress(
        displacement,
        properties,
        study=study,
        temperature=selected_temperature,
    ) - thermal_expansion_stress(
        selected_temperature,
        properties,
        study=study,
        dimension=dimension,
    )


def stress_from_strain(strain_tensor, properties, *, study=None, temperature=None):
    """Return elastic stress from an explicit strain tensor.

    Unlike :func:`stress`, this function does not infer strain from a
    displacement.  It is the constitutive boundary used by eigenstrain
    lowering and other expert kinematic offsets.
    """

    orientation = getattr(properties, "orientation", None)
    properties = getattr(properties, "material", properties)
    eps = strain_tensor
    shape = tuple(getattr(eps, "ufl_shape", ()))
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("stress_from_strain requires one square strain tensor.")
    dimension = int(shape[0])
    if isinstance(properties, ElasticIsotropicProperties) or (
        hasattr(properties, "young") and hasattr(properties, "poisson")
    ):
        young, poisson = _elastic_coefficients(properties, temperature, eps)
        mu = young / (2.0 * (1.0 + poisson))
        if dimension == 2 and getattr(study, "assumption", None) == "plane_stress":
            lambda_ = young * poisson / (1.0 - poisson**2)
        else:
            lambda_ = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        return lambda_ * ufl.tr(eps) * ufl.Identity(dimension) + 2.0 * mu * eps
    basis = _orientation_basis(orientation, dimension)
    local = eps if basis is None else ufl.dot(ufl.transpose(basis), ufl.dot(eps, basis))
    stiffness = ufl.as_matrix(np.asarray(properties.stiffness_voigt).tolist())
    if dimension == 2:
        vector = ufl.as_vector([local[0, 0], local[1, 1], 2.0 * local[0, 1]])
        local_stress = stress_voigt_to_tensor_2d(ufl.dot(stiffness, vector))
    elif dimension == 3:
        vector = engineering_strain_voigt_3d_from_tensor(local)
        local_stress = stress_voigt_to_tensor_3d(ufl.dot(stiffness, vector))
    else:
        raise ValueError(
            "stress_from_strain supports two- and three-dimensional tensors."
        )
    if basis is None:
        return local_stress
    return ufl.dot(basis, ufl.dot(local_stress, ufl.transpose(basis)))


def thermal_expansion_stress(temperature, properties, *, study=None, dimension=None):
    """Return positive ``C:epsilon_thermal`` for an equivalent thermal load."""

    selected = field_api.unwrap(temperature)
    selected_dimension = int(
        dimension if dimension is not None else getattr(study, "dimension", 3)
    )
    young, poisson = _elastic_coefficients(properties, selected, selected)
    lambda_ = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    mu = young / (2.0 * (1.0 + poisson))
    alpha_delta = _thermal_dilatation(selected, properties)
    if _axisymmetric.is_axisymmetric(study):
        return (2.0 * mu + 3.0 * lambda_) * alpha_delta * ufl.Identity(3)
    if selected_dimension == 2 and getattr(study, "assumption", None) == "plane_stress":
        plane_stress_lambda = young * poisson / (1.0 - poisson**2)
        factor = 2.0 * (mu + plane_stress_lambda)
    elif (
        selected_dimension == 2 and getattr(study, "assumption", None) == "plane_strain"
    ):
        factor = 2.0 * mu + 3.0 * lambda_
    else:
        factor = 2.0 * mu + selected_dimension * lambda_
    return factor * alpha_delta * ufl.Identity(selected_dimension)


def isotropic_plane_strain_2d(
    displacement, properties: ElasticIsotropicProperties, *, temperature=None
):
    """2D isotropic plane-strain stress."""

    displacement = field_api.unwrap(displacement)
    eps = strain(displacement)
    young, poisson = _elastic_coefficients(properties, temperature, eps)
    lambda_ = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    mu = young / (2.0 * (1.0 + poisson))
    return lambda_ * ufl.tr(eps) * ufl.Identity(2) + 2.0 * mu * eps


def isotropic_plane_stress_2d(
    displacement, properties: ElasticIsotropicProperties, *, temperature=None
):
    """2D isotropic plane-stress stress."""

    displacement = field_api.unwrap(displacement)
    eps = strain(displacement)
    young, poisson = _elastic_coefficients(properties, temperature, eps)
    mu = young / (2.0 * (1.0 + poisson))
    plane_stress_lambda = young * poisson / (1.0 - poisson**2)
    return plane_stress_lambda * ufl.tr(eps) * ufl.Identity(2) + 2.0 * mu * eps


def anisotropic_stress_2d(
    displacement,
    properties: ElasticAnisotropic2DProperties,
    *,
    study=None,
    orientation=None,
):
    """2D anisotropic stress from engineering-strain Voigt stiffness."""

    displacement = field_api.unwrap(displacement)
    if study is not None:
        _require_2d_study_supported(study)
        if _axisymmetric.is_axisymmetric(study):
            raise NotImplementedError(
                "Axisymmetric elasticity currently supports isotropic materials; "
                "a planar 3-component stiffness matrix does not define the hoop response."
            )
    eps = strain(displacement)
    basis = _orientation_basis(orientation, 2)
    if basis is not None:
        eps = ufl.dot(ufl.transpose(basis), ufl.dot(eps, basis))
    strain_voigt = ufl.as_vector([eps[0, 0], eps[1, 1], 2.0 * eps[0, 1]])
    stress_voigt = ufl.dot(
        ufl.as_matrix(properties.stiffness_voigt.tolist()), strain_voigt
    )
    local_stress = stress_voigt_to_tensor_2d(stress_voigt)
    if basis is None:
        return local_stress
    return ufl.dot(basis, ufl.dot(local_stress, ufl.transpose(basis)))


def anisotropic_stress_3d(
    displacement,
    properties: ElasticAnisotropic3DProperties,
    *,
    study=None,
    orientation=None,
):
    """3D anisotropic stress with an optional independent material frame."""

    displacement = field_api.unwrap(displacement)
    if study is not None:
        _require_elastic_study_supported(study)
        if getattr(study, "dimension", None) != 3:
            raise ValueError("3D anisotropic elasticity requires a 3D Study.")
    eps = strain(displacement)
    basis = _orientation_basis(orientation, 3)
    if basis is not None:
        eps = ufl.dot(ufl.transpose(basis), ufl.dot(eps, basis))
    strain_voigt = engineering_strain_voigt_3d_from_tensor(eps)
    stress_voigt = ufl.dot(
        ufl.as_matrix(properties.stiffness_voigt.tolist()), strain_voigt
    )
    local_stress = stress_voigt_to_tensor_3d(stress_voigt)
    if basis is None:
        return local_stress
    return ufl.dot(basis, ufl.dot(local_stress, ufl.transpose(basis)))


def stress(displacement, properties, *, study=None, temperature=None):
    """Dispatch to the matching elastic stress relation."""

    orientation = getattr(properties, "orientation", None)
    properties = getattr(properties, "material", properties)

    if isinstance(properties, ElasticIsotropicProperties):
        return isotropic_stress(
            displacement, properties, study=study, temperature=temperature
        )
    if isinstance(properties, ElasticAnisotropic2DProperties):
        return anisotropic_stress_2d(
            displacement, properties, study=study, orientation=orientation
        )
    if isinstance(properties, ElasticAnisotropic3DProperties):
        return anisotropic_stress_3d(
            displacement, properties, study=study, orientation=orientation
        )
    if hasattr(properties, "stiffness_voigt"):
        components = np.asarray(properties.stiffness_voigt).shape[0]
        if components == 3:
            return anisotropic_stress_2d(
                displacement, properties, study=study, orientation=orientation
            )
        if components == 6:
            return anisotropic_stress_3d(
                displacement, properties, study=study, orientation=orientation
            )
    if hasattr(properties, "young") and hasattr(properties, "poisson"):
        return isotropic_stress(
            displacement, properties, study=study, temperature=temperature
        )
    raise TypeError(f"unsupported elastic properties object: {type(properties)!r}")


def _orientation_basis(orientation, dimension: int):
    if orientation is None:
        return None
    basis = np.asarray(getattr(orientation, "basis", orientation), dtype=float)
    if basis.shape != (dimension, dimension):
        raise ValueError(
            f"material orientation must provide a {dimension}x{dimension} basis."
        )
    return ufl.as_matrix(basis.tolist())


def _coefficient(properties, name: str, temperature=None):
    if hasattr(properties, "coefficient"):
        if temperature is None:
            raise ValueError(
                f"Temperature-dependent {name} requires a known temperature field."
            )
        return properties.coefficient(name, field_api.unwrap(temperature))
    return getattr(properties, name)


def _elastic_coefficients(properties, temperature=None, strain_tensor=None):
    values = (
        _coefficient(properties, "young", temperature),
        _coefficient(properties, "poisson", temperature),
    )
    if strain_tensor is not None and all(isinstance(x, (int, float, np.number)) for x in values):
        from ..backends._coefficients import live_scalars
        return live_scalars(strain_tensor, *values)
    return values


def _require_elastic_study_supported(study) -> None:
    if hasattr(study, "require"):
        study.require(physics="solid_mechanics")
    if getattr(study, "dimension", None) == 2:
        _require_2d_study_supported(study)


def _require_2d_study_supported(study) -> None:
    assumption = getattr(study, "assumption", None)
    if assumption not in {"plane_stress", "plane_strain", "axisymmetric"}:
        raise ValueError(
            "2D elasticity requires study.assumption='plane_stress', "
            "'plane_strain', or 'axisymmetric'."
        )


def isotropic_elastic(
    *,
    young: float,
    density: float,
    poisson: float,
    name: str = "isotropic elastic",
) -> ElasticIsotropicProperties:
    """Create isotropic linear-elastic properties."""

    return ElasticIsotropicProperties(
        name=name, young=young, density=density, poisson=poisson
    )


def thermoelastic(
    *,
    young: float,
    density: float,
    poisson: float,
    thermal_expansion: float,
    conductivity: float,
    specific_heat: float,
    reference_temperature: float = 293.15,
    name: str = "isotropic thermoelastic",
) -> ThermoElasticIsotropicProperties:
    """Create one material record for sequential thermal-stress workflows."""

    return ThermoElasticIsotropicProperties(
        name=name,
        young=young,
        density=density,
        poisson=poisson,
        thermal_expansion=thermal_expansion,
        conductivity=conductivity,
        specific_heat=specific_heat,
        reference_temperature=reference_temperature,
    )


def temperature_dependent_thermoelastic(
    *,
    young,
    density: float,
    poisson,
    thermal_expansion,
    conductivity,
    specific_heat,
    reference_temperature: float = 293.15,
    name: str = "temperature-dependent isotropic thermoelastic",
) -> TemperatureDependentThermoElasticProperties:
    """Create tabulated properties for sequential thermo-mechanics."""

    return TemperatureDependentThermoElasticProperties(
        name=name,
        young=young,
        density=density,
        poisson=poisson,
        thermal_expansion=thermal_expansion,
        conductivity=conductivity,
        specific_heat=specific_heat,
        reference_temperature=reference_temperature,
    )


def anisotropic_elastic_2d(
    *,
    stiffness_voigt,
    density: float,
    name: str = "anisotropic elastic 2D",
) -> ElasticAnisotropic2DProperties:
    """Create 2D anisotropic linear-elastic properties."""

    return ElasticAnisotropic2DProperties(
        name=name,
        stiffness_voigt=np.asarray(stiffness_voigt, dtype=float),
        density=density,
    )


def anisotropic_elastic_3d(
    *,
    stiffness_voigt,
    density: float,
    name: str = "anisotropic elastic 3D",
) -> ElasticAnisotropic3DProperties:
    """Create 3D anisotropic elasticity in engineering Voigt notation."""

    return ElasticAnisotropic3DProperties(
        name=name,
        stiffness_voigt=np.asarray(stiffness_voigt, dtype=float),
        density=density,
    )


def orthotropic_plane_stress_2d(
    *,
    ex: float,
    ey: float,
    nuxy: float,
    gxy: float,
    density: float,
    name: str = "orthotropic plane-stress elastic 2D",
) -> ElasticAnisotropic2DProperties:
    """Create 2D orthotropic plane-stress elastic properties."""

    nuyx = nuxy * ey / ex
    denom = 1.0 - nuxy * nuyx
    C = np.array(
        [
            [ex / denom, nuyx * ex / denom, 0.0],
            [nuxy * ey / denom, ey / denom, 0.0],
            [0.0, 0.0, gxy],
        ],
        dtype=float,
    )
    return ElasticAnisotropic2DProperties(
        name=name,
        stiffness_voigt=C,
        density=density,
        model="orthotropic_plane_stress_2d",
    )


def orthotropic_elastic_3d(
    *,
    ex: float,
    ey: float,
    ez: float,
    nuxy: float,
    nuxz: float,
    nuyz: float,
    gxy: float,
    gxz: float,
    gyz: float,
    density: float,
    name: str = "orthotropic elastic 3D",
) -> ElasticAnisotropic3DProperties:
    """Create a reciprocal, positive-definite 3D orthotropic material."""

    values = (ex, ey, ez, gxy, gxz, gyz, density)
    if any(not np.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("Orthotropic moduli and density must be positive and finite.")
    if any(not np.isfinite(value) for value in (nuxy, nuxz, nuyz)):
        raise ValueError("Orthotropic Poisson ratios must be finite.")
    compliance = np.array(
        [
            [1.0 / ex, -nuxy / ex, -nuxz / ex, 0.0, 0.0, 0.0],
            [-nuxy / ex, 1.0 / ey, -nuyz / ey, 0.0, 0.0, 0.0],
            [-nuxz / ex, -nuyz / ey, 1.0 / ez, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 / gyz, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0 / gxz, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / gxy],
        ],
        dtype=float,
    )
    if np.min(np.linalg.eigvalsh(compliance)) <= 0.0:
        raise ValueError(
            "Orthotropic engineering constants do not define stable elasticity."
        )
    return ElasticAnisotropic3DProperties(
        name=name,
        stiffness_voigt=np.linalg.inv(compliance),
        density=density,
        model="orthotropic_linear_elastic_3d",
    )


IsotropicElasticMaterial = ElasticIsotropicProperties
AnisotropicElasticMaterial2D = ElasticAnisotropic2DProperties
AnisotropicElasticMaterial3D = ElasticAnisotropic3DProperties
