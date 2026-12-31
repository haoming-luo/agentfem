# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Elasticity operators in engineering FEM notation."""

from __future__ import annotations

import ufl

from agentfem import _axisymmetric, forms
from agentfem.constitutive import elasticity
from agentfem.operators.core import OperatorForm


def stiffness_operator(
    displacement,
    test_function=None,
    properties=None,
    *,
    study=None,
    temperature=None,
    measure=ufl.dx,
) -> OperatorForm:
    """Create an elastic stiffness/internal virtual-work operator ``K``."""

    if study is not None and hasattr(study, "require"):
        study.require(physics="solid_mechanics")
    trial, test, props = _elastic_args(displacement, test_function, properties)
    weight = _axisymmetric.integration_weight(trial, study)
    return OperatorForm(
        name="K",
        kind="elastic_stiffness_operator",
        role="matrix",
        family="elasticity",
        expression=forms._gradient_product(ufl.inner(
            elasticity.stress(trial, props, study=study, temperature=temperature),
            elasticity.strain(test, study=study),
        ) * weight, measure),
    )


def elastic_stiffness(
    displacement, properties, *, study=None, temperature=None, measure=ufl.dx,
    mean_dilatation: bool | str = False,
) -> OperatorForm:
    """Elastic stiffness, optionally with cell-mean volumetric strain.

    Opt in for isotropic plane-strain Quad4 or 3-D Hex8 on a fixed mesh.
    Affine prism15 uses a cell-linear projection of volumetric strain;
    recover this field with projected_dilatation.
    "in_plane" also supports T6 (cell mean) and affine nodal Q8 (linear
    projection); use projected_dilatation for matching mean stress.
    True preserves the full 3-D deviator. On Quad4, "in_plane" preserves
    the 2-D deviator and fixes the projected thickness strain at zero.
    Recover mean stress from the cell mean of bulk modulus times div(u),
    not extrema of the unconstrained pointwise divergence.
    """
    if not isinstance(mean_dilatation, bool) and mean_dilatation != "in_plane":
        raise TypeError('mean_dilatation must be boolean or "in_plane".')
    if mean_dilatation:
        if temperature is not None or measure is not ufl.dx:
            raise ValueError("Mean dilatation requires an unweighted mechanical domain.")
        if study is None or study.analysis != "linear_static":
            raise ValueError("Mean dilatation requires a linear static solid study.")
        study.require(physics="solid_mechanics")
        if study.dimension == 3:
            if mean_dilatation == "in_plane":
                raise ValueError("In-plane mean dilatation requires plane strain.")
            if displacement.space.mesh.topology.cell_name() == "prism":
                from ._plane_projection import stiffness
                return stiffness(displacement, properties)
            from ._selective_hex import selective_stiffness
            return selective_stiffness(displacement, properties)
        if study.assumption != "plane_strain":
            raise ValueError("Mean dilatation requires plane_strain or 3D kinematics.")
        if mean_dilatation == "in_plane" and (
            displacement.space.mesh.topology.cell_name() == "triangle"
            or displacement.space.ufl_element().embedded_superdegree != 1
        ):
            from ._plane_projection import stiffness
            return stiffness(displacement, properties)
        return _mean_dilatation_quad(displacement, properties, in_plane=mean_dilatation == "in_plane")
    return stiffness_operator(
        displacement, properties, study=study, temperature=temperature, measure=measure
    )


def mixed_elastic_stiffness(pair, material, *, study) -> OperatorForm:
    """Static isotropic displacement/pressure elasticity on straight triangles.

    P is compression-positive, i.e. minus the 3-D mean stress. P2/P1 uses
    Taylor-Hood. P1/P1 adds a local pressure projection (Dohrmann-Bochev).
    Use the displacement subfield for loads and supports. Do not pin P:
    finite bulk compliance supplies the pressure reference.
    """
    from agentfem.fields import DisplacementPressureUnknown
    from agentfem.materials.properties import ElasticIsotropicProperties
    from dolfinx import fem

    if not isinstance(pair, DisplacementPressureUnknown) or pair.pressure_family != "CG":
        raise TypeError("Use displacement_pressure with pressure_family='CG', pressure_degree=1.")
    if type(material) is not ElasticIsotropicProperties:
        raise TypeError("Mixed elasticity requires constant isotropic elasticity.")
    if (study is None or study.analysis != "linear_static" or study.dimension != 2
            or study.assumption != "plane_strain"):
        raise ValueError("Mixed elasticity requires a static plane_strain study.")
    study.require(physics="solid_mechanics")
    mesh = pair.space.mesh
    if (mesh.topology.cell_name() != "triangle" or mesh.geometry.dim != 2
            or mesh.ufl_domain().ufl_coordinate_element().embedded_superdegree != 1):
        raise ValueError("Mixed elasticity requires affine triangles in 2D.")
    u, p = pair.trial
    v, q = pair.test
    twice_mu = fem.Constant(mesh, float(2*material.mu))
    compliance = fem.Constant(mesh, float(3*(1-2*material.poisson)/material.young))
    du, dv = ufl.div(u), ufl.div(v)
    dev = ufl.inner(ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v))) - du*dv/3
    full = ufl.dx(degree=2)
    a = (twice_mu*dev - p*dv - q*du - compliance*p*q)*full
    equal_order = pair.displacement_degree == 1
    if equal_order:
        # On affine P1 triangles the centroid values are the exact means.
        # M_consistent - M_centroid integrates (p-mean p)(q-mean q).
        fluctuation = p*q/twice_mu
        a = a - fluctuation*full + fluctuation*ufl.dx(degree=1)
    return OperatorForm(
        name="K", family="elasticity", role="matrix", kind="mixed_elastic_stiffness",
        expression=a, metadata={"pressure": "compression_positive",
                                "formulation": "local_pressure_projection" if equal_order
                                else "taylor_hood"},
    )


def _mean_dilatation_quad(displacement, material, *, in_plane=False):
    """Condense one constant pressure per bilinear quadrilateral."""
    from agentfem.materials.properties import ElasticIsotropicProperties

    mesh = displacement.space.mesh
    el = displacement.space.ufl_element()
    if (mesh.topology.cell_name() != "quadrilateral" or mesh.geometry.dim != 2
            or mesh.ufl_domain().ufl_coordinate_element().embedded_superdegree != 1
            or el.family_name != "P" or el.embedded_superdegree != 1
            or el.discontinuous or el.reference_value_shape != (2,)):
        raise ValueError("Mean dilatation requires continuous vector Q1 on Quad4.")
    if type(material) is not ElasticIsotropicProperties:
        raise TypeError("Mean dilatation requires constant isotropic elasticity.")
    u, v = displacement.trial, displacement.test
    volume = ufl.div(u)*ufl.div(v)
    # Isotropic energy of the corrected strain
    # eps + (mean(div u) - div u) I_d / d, where I_d spans the selected axes.
    d = 2 if in_plane else 3
    shear = ufl.inner(elasticity.strain(u), elasticity.strain(v)) - volume/d
    bulk = material.lambda_ + 2*material.mu/d
    # det(J) and div(u)*det(J) are affine on the reference Quad4, so the
    # centre rule computes the exact product of cell means times cell area.
    return OperatorForm(
        name="K", kind="elastic_stiffness_operator", family="elasticity", role="matrix",
        expression=(2*material.mu*shear*ufl.dx(degree=2) + bulk*volume*ufl.dx(degree=1)),
        metadata={"volumetric_strain": "cell_mean", "deviatoric_rule": "2x2",
                  "projection_dimension": d},
    )


def stress_work_vector(test, stress, *, measure=ufl.dx, name="F_stress"):
    """Integrate a prescribed symmetric Cartesian stress against virtual strain.

    Pass the displacement test (not the mixed pair). On a membrane use
    tangential force per width in global axes. A uniform -p I over a solid
    gives the inward pressure on its entire closed boundary by divergence.
    This is reference work, not a follower load or an axisymmetric reduction.
    """
    import numpy as np
    from dolfinx import fem

    domain = ufl.domain.extract_unique_domain(test)
    dim = domain.geometric_dimension
    if test.ufl_shape != (dim,):
        raise ValueError("Expected a Cartesian displacement test.")
    values = np.asarray(stress, dtype=float)
    if (values.shape != (dim, dim) or not np.isfinite(values).all()
            or not np.allclose(values, values.T, rtol=1.e-12, atol=0.)):
        raise ValueError("Use a finite symmetric Cartesian stress matrix.")
    argument, = ufl.algorithms.extract_arguments(test)
    tensor = fem.Constant(argument.ufl_function_space().mesh, values)
    return OperatorForm(name=name, kind="stress_work", family="elasticity", role="vector",
                        expression=ufl.inner(tensor, ufl.sym(ufl.grad(test)))*measure,
                        metadata={"stress": values.tolist()})


def internal_force_vector(
    displacement, test_function=None, properties=None, *, study=None, measure=ufl.dx
) -> OperatorForm:
    """Create an elastic internal-force vector contribution."""

    if study is not None and hasattr(study, "require"):
        study.require(physics="solid_mechanics")
    trial, test, props = _elastic_args(displacement, test_function, properties)
    weight = _axisymmetric.integration_weight(trial, study)
    return OperatorForm(
        name="F_int",
        kind="elastic_internal_force_vector",
        role="vector",
        family="elasticity",
        expression=forms._gradient_product(ufl.inner(
            elasticity.stress(trial, props, study=study),
            elasticity.strain(test, study=study),
        ) * weight, measure),
    )


def thermal_expansion_vector(
    target,
    temperature,
    properties,
    *,
    study=None,
    measure=ufl.dx,
    name: str = "F_thermal",
) -> OperatorForm:
    """Equivalent nodal load produced by isotropic thermal expansion."""

    from agentfem import eigenstrains

    return eigenstrain_vector(
        target,
        eigenstrains.thermal(temperature),
        properties,
        study=study,
        measure=measure,
        name=name,
    )


def eigenstrain_vector(
    target,
    source,
    properties,
    *,
    study=None,
    measure=ufl.dx,
    name: str = "F_eigenstrain",
) -> OperatorForm:
    """Equivalent nodal load produced by one explicit eigenstrain source."""

    if hasattr(target, "test"):
        test = target.test
        dimension = len(target.value)
    else:
        test = target
        dimension = len(test)
    stress = source.equivalent_stress(
        properties,
        study=study,
        dimension=dimension,
    )
    if isinstance(stress, ufl.constantvalue.Zero):
        # Zero expansion/eigenstrain must still produce a linear zero load,
        # not a domain-less scalar form after UFL simplification.
        import numpy as np
        from dolfinx import fem

        stress = fem.Constant(
            ufl.domain.extract_unique_domain(test), np.zeros(stress.ufl_shape)
        )
    weight = _axisymmetric.integration_weight(test, study)
    base_properties = getattr(properties, "material", properties)
    metadata = {
        "eigenstrain": source.summary(),
        "material": getattr(properties, "name", type(properties).__name__),
    }
    if hasattr(base_properties, "reference_temperature"):
        metadata["reference_temperature"] = base_properties.reference_temperature
    if hasattr(base_properties, "thermal_expansion"):
        coefficient = base_properties.thermal_expansion
        metadata["thermal_expansion"] = (
            coefficient.as_dict()
            if hasattr(coefficient, "as_dict")
            else coefficient
        )
    return OperatorForm(
        name=name,
        kind="eigenstrain_vector",
        role="vector",
        family="eigenstrain",
        expression=forms._gradient_product(
            ufl.inner(stress, elasticity.strain(test, study=study)) * weight, measure),
        metadata=metadata,
    )


def _elastic_args(displacement, test_function=None, properties=None):
    if hasattr(displacement, "trial") and hasattr(displacement, "test"):
        if properties is None:
            properties = test_function
        if properties is None:
            raise ValueError("properties are required for an elastic operator.")
        return displacement.trial, displacement.test, properties
    if test_function is None or properties is None:
        raise ValueError(
            "stiffness_operator requires either (UnknownField, properties) "
            "or (trial_function, test_function, properties)."
        )
    return displacement, test_function, properties
