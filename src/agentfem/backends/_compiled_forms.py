# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind install-owned FFCx forms on serial DOLFINx 0.11 without a compiler."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import re
import sys
import sysconfig

import basix
import dolfinx
from dolfinx import fem
from dolfinx.fem.forms import CompiledForm, get_integration_domains
import ffcx
import numpy as np
import ufl


class UnsupportedForm(ValueError):
    """Preserve a machine-readable refusal without falling back to compilation."""

    agentfem_code = "AFM-FORM-UNSUPPORTED"

    def __init__(self, reason):
        super().__init__(f"{self.agentfem_code}: {reason} Run this project on a JIT-enabled target.")


def directory():
    # No search in project directories, PYTHONPATH or downloaded results.
    return Path(sys.prefix) / "share" / "agentfem" / "forms-v1"


def identity():
    return {
        "schema": 1, "platform": sys.platform, "machine": platform.machine(),
        "extension": sysconfig.get_config_var("EXT_SUFFIX"),
        "dolfinx": dolfinx.__version__, "ufl": ufl.__version__,
        "ffcx": ffcx.__version__, "basix": basix.__version__, "scalar": "float64",
    }


def signature(expr):
    # One marked exterior region; the numeric marker is a runtime binding.
    # Canonicalize only that marker, never coefficient order or quadrature.
    sides = [i for i in expr.integrals() if i.integral_type() == "exterior_facet"]
    if not sides:
        return expr, None
    if len(sides) != 1 or not isinstance(sides[0].subdomain_id(), int):
        raise UnsupportedForm("Expected one marked exterior integral.")
    side = sides[0]
    normalized = ufl.Form([
        i.reconstruct(subdomain_id=1) if i is side else i for i in expr.integrals()
    ])
    return normalized, side


def tet15_templates(space):
    """Only these exact two operators use the certified Tet15 basis."""
    from .. import studies
    from ..constitutive.elasticity import isotropic_elastic
    from ..operators.elasticity import internal_force_vector, stiffness_operator

    test = ufl.TestFunction(space)
    study = studies.static_solid(dimension=3)
    material = isotropic_elastic(young=1., poisson=.25, density=1.)
    return {
        "stiffness": stiffness_operator(ufl.TrialFunction(space), test, material, study=study).expression,
        "internal_force": internal_force_vector(fem.Function(space), test, material, study=study).expression,
    }


def form_key(form):
    """Resolve only certified custom bases; never guess by shape or rank.

    Basix's custom element signature includes computed floating-point
    coefficients. Compare the complete UFL expression to the exact local
    template; the basis itself is verified against independent polynomials.
    Keep the original expression for both FFCx and create_form.
    """
    key = form.signature()
    args = form.arguments()
    if not args:
        return key
    space = args[0].ufl_function_space()
    if (not isinstance(space, fem.FunctionSpace)
            or space.mesh.topology.cell_name() != "tetrahedron"
            or space.mesh.geometry.dim != 3 or space.ufl_element().reference_value_shape != (3,)):
        return key
    from ..elements.tet15_mass import is_tet15_space
    if not is_tet15_space(space):
        return key
    import basix.ufl
    coordinate = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,),
                                    lagrange_variant=basix.LagrangeVariant.gll_warped)
    if space.mesh.ufl_domain().ufl_coordinate_element() != coordinate:
        return key
    for name, template in tet15_templates(space).items():
        if key == template.signature():
            return "tet15-p2-enriched-v1:" + name
    return key


def _manifest():
    root = directory().resolve()
    try:
        record = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("AFM-FORM-PACK: install the matching precompiled forms.") from exc
    if record.get("runtime") != identity():
        raise RuntimeError("AFM-FORM-ABI: install forms matching this Python and DOLFINx build.")
    return record


def probe(*, load=True):
    """Validate all bytes. Doctor also loads and checks every exported symbol."""
    record = _manifest()
    forms = record["forms"]
    groups = record.get("groups", {})
    if (not isinstance(groups, dict) or groups.keys() != set(SCOPES)
            or not all(isinstance(keys, list) and keys for keys in groups.values())
            or set().union(*groups.values()) != forms.keys()):
        raise RuntimeError("AFM-FORM-PACK: incomplete installed forms.")
    for key in forms:
        if load:
            _load(key)
        else:
            _checked_binary(record, key)


# The builder and both capability readers consume this same catalogue.
# These are approximation spaces, not CAD import types. Curved solid
# forms use degree-two geometry; shell gradients are section evaluation only.
PLANE = ("triangle", "quadrilateral")
SOLID = ("tetrahedron", "hexahedron")
CATALOG = {
    "serial_shell_equilibrium_float64": ("shell_equilibrium", PLANE, 2),
    "serial_shell_gradient_float64": ("shell_gradient", PLANE, 2),
    "serial_q2_stvk_float64": ("stvk", ("quadrilateral",), 2),
    "serial_q1_shell_float64": ("linear_shell", ("quadrilateral",), 1),
    "serial_q2_curved_solid_float64": ("curved_solid", ("hexahedron",), 2),
    "serial_q1_steady_heat_convection_float64": ("heat", ("quadrilateral",), 1),
    "serial_p1_q1_steady_heat_float64": ("heat", PLANE + SOLID, 1),
    "serial_p1_q1_plane_elasticity_float64": ("elasticity", PLANE, 1),
    "serial_p2_q2_plane_elasticity_float64": ("elasticity", PLANE, 2),
    "serial_p1_q1_solid_elasticity_float64": ("elasticity", SOLID, 1),
    "serial_p2_q2_solid_elasticity_float64": ("elasticity", SOLID, 2),
    "serial_p1_q1_transient_heat_float64": ("transient_heat", PLANE + SOLID, 1),
    "serial_tet15_elasticity_float64": ("tet15_elasticity", ("tetrahedron",), 2),
    "serial_p1_q1_j2_float64": ("small_strain_j2", SOLID, 1),
    "serial_p1_q1_periodic_elasticity_float64": ("periodic_elasticity", PLANE + SOLID, 1),
    "serial_p2_q2_periodic_elasticity_float64": ("periodic_elasticity", PLANE, 2),
    "serial_q6_axisymmetric_creep_float64": ("axisymmetric_creep", ("quadrilateral",), 6),
    "serial_p1_q1_creep_float64": ("creep", SOLID, 1),
    "serial_p1_q1_maxwell_float64": ("maxwell", SOLID, 1),
    "serial_p1_q1_creep_heat_float64": ("creep_heat", SOLID, 1),
    "serial_p1_q1_finite_history_float64": ("finite_history", PLANE, 1),
    "serial_p1_q1_neo_hookean_float64": ("neo_hookean", SOLID, 1),
    "serial_q2_neo_hookean_plane_strain_float64": ("neo_hookean", ("quadrilateral",), 2),
    "serial_p1_q1_reaction_diffusion_float64": ("reaction_diffusion", PLANE + SOLID, 1),
}
SCOPES = tuple(CATALOG)


def space_records():
    """Report actual interpolation orders; quadrature order is not a field degree."""
    for physics, cells, degree in CATALOG.values():
        if physics == "tet15_elasticity":
            yield dict(physics=physics, cells=list(cells), degree=degree, geometry_degree=1,
                       enrichment="face_and_cell_bubbles", embedded_superdegree=4,
                       operation="stiffness_and_internal_force")
        elif physics == "axisymmetric_creep":
            yield dict(physics=physics, cells=list(cells), degree=degree, geometry_degree=1,
                       quadrature_degree=2*degree, operation="pressure_and_creep_equilibrium")
        elif physics == "finite_history":
            yield dict(physics=physics, cells=list(cells), degree=degree, geometry_degree=1,
                       quadrature_degree=2, operation="first_piola_equilibrium")
        elif physics in {"shell_gradient", "shell_equilibrium"}:
            for cell, translation, rotation in (("triangle", 2, "CR1"), ("quadrilateral", 1, "Q1")):
                yield dict(physics=physics, cells=[cell], degree=translation,
                           rotation=rotation, geometry_degree=1, quadrature_degree=degree,
                           operation=("section_gradient_only" if physics == "shell_gradient"
                                      else "flat_shell_and_spatial_tools"),
                           global_equilibrium=physics == "shell_equilibrium")
        else:
            yield dict(physics=physics, cells=list(cells), degree=degree,
                       geometry_degree=2 if physics == "curved_solid" else 1)


def _checked_binary(record, key):
    root = directory().resolve()
    entry = record["forms"].get(key)
    if entry is None:
        raise UnsupportedForm("No installed kernel matches this element and weak form.")
    name = entry["module"]
    kind = "expression" if key.startswith("expression:") else "form"
    if not re.fullmatch(rf"libffcx_{kind}s_[0-9a-f]+", name):
        raise RuntimeError("AFM-FORM-PACK: invalid extension name.")
    binary = (root / (name + record["runtime"]["extension"])).resolve()
    if binary.parent != root or not binary.is_file() or (
        hashlib.sha256(binary.read_bytes()).hexdigest() != entry["sha256"]
    ):
        raise RuntimeError("AFM-FORM-INTEGRITY: reinstall the precompiled forms.")
    if not isinstance(entry.get("symbol"), str) or not entry["symbol"].startswith(kind + "_"):
        raise RuntimeError("AFM-FORM-PACK: invalid kernel symbol.")
    return binary, name, kind, entry["symbol"]


@lru_cache(maxsize=None)
def _load(key):
    binary, name, kind, symbol = _checked_binary(_manifest(), key)
    spec = importlib.util.spec_from_file_location(name, binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    symbols = [s for s in dir(module.lib) if s.startswith(kind + "_")]
    if symbols != [symbol]:
        raise RuntimeError("AFM-FORM-PACK: unexpected form symbol.")
    return module, getattr(module.lib, symbol)


def expression_key(expr, points):
    """Use FFCx renumbering and exact point bytes, independent of NumPy print options."""
    from ffcx.naming import compute_signature
    x = np.ascontiguousarray(points, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise UnsupportedForm("Expected finite reference cell points.")
    tag = f"{x.shape}:{hashlib.sha256(x.tobytes()).hexdigest()}"
    # Unlike Form.signature(), FFCx expression keys do not renumber
    # differentiation labels. The global counter changes with model order.
    # Rename labels only for lookup; keep distinct variables distinct.
    from ufl.variable import Label
    labels = ufl.algorithms.analysis.extract_type(expr, Label)
    if labels:
        from ufl.corealg.map_dag import map_expr_dag
        local = {label: Label(i) for i, label in enumerate(sorted(labels, key=lambda v: v.count()))}

        def canonical(node, *operands):
            if isinstance(node, Label):
                return local[node]
            if all(a is b for a, b in zip(node.ufl_operands, operands)):
                return node
            return node._ufl_expr_reconstruct_(*operands)

        expr = map_expr_dag(canonical, expr)
    return "expression:" + compute_signature([(expr, np.empty((0, 0)))], tag)


class InstalledExpression(fem.Expression):
    """DOLFINx 0.11 expression with an installed UFCx kernel, not a JIT call."""

    def __init__(self, expr, points):
        from dolfinx.cpp.fem import create_expression_float64

        domain, = ufl.domain.extract_domains(expr)
        mesh = domain.ufl_cargo()
        if (mesh.comm.size != 1 or mesh.geometry.x.dtype != np.float64
                or ufl.algorithms.extract_arguments(expr)):
            raise UnsupportedForm("Expected a serial float64 cell expression without arguments.")
        mod, kernel = _load(expression_key(expr, points))
        fields = ufl.algorithms.extract_coefficients(expr)
        constants = ufl.algorithms.analysis.extract_constants(expr)
        if (any(not isinstance(f, fem.Function) or f.function_space.mesh.ufl_domain() != domain
                or f.x.array.dtype != np.float64 for f in fields)
                or any(c.value.dtype != np.float64 for c in constants)):
            raise UnsupportedForm("Expected float64 data on the integration mesh.")
        self._ufl_expression, self._ufcx_expression = expr, kernel
        self._argument_space, self._code = None, ""
        self._module = mod
        positions = kernel.original_coefficient_positions
        self._cpp_object = create_expression_float64(
            mod.ffi.cast("uintptr_t", mod.ffi.addressof(kernel)),
            [fields[positions[i]]._cpp_object for i in range(kernel.num_coefficients)],
            [c._cpp_object for c in constants], [], None,
        )
        if not np.array_equal(self.X(), points):
            raise RuntimeError("AFM-FORM-PACK: unexpected integration points.")


def compile_integral(expr, space):
    """Bind a scalar or single-space diagnostic on the same mesh as the solution."""
    return fem.form(expr) if dolfinx.has_petsc else bind(expr, space)[0]


def bind(expr, space):
    if space.mesh.comm.size != 1 or space.mesh.geometry.x.dtype != np.float64:
        raise UnsupportedForm("Requires one rank and real float64 geometry.")
    normalized, side = signature(expr)
    key = form_key(normalized)
    mod, kernel = _load(key)
    if any(a.ufl_function_space() != space for a in expr.arguments()):
        raise UnsupportedForm("Expected one argument space.")
    coefficients = {c: c for c in normalized.coefficients()}
    if any(not isinstance(c, fem.Function) or c.function_space.mesh is not space.mesh
           for c in coefficients):
        raise UnsupportedForm("Expected fields on the integration mesh.")
    regions = {} if side is None else _exterior_domains(side, space)
    constants = {c: c for c in normalized.constants()}
    if (any(c.x.array.dtype != np.float64 for c in coefficients)
            or any(c.value.dtype != np.float64 for c in constants)):
        raise UnsupportedForm("Expected float64 coefficients and constants.")
    compiled = CompiledForm(normalized, kernel, mod, "", np.float64)
    form = fem.create_form(
        compiled, [space] * len(expr.arguments()), space.mesh,
        regions, coefficients, constants,
    )
    return form, key


def _exterior_domains(side, space):
    kind = fem.IntegralType.exterior_facet
    tags = side.subdomain_data()
    if tags is None or tags.topology != space.mesh.topology._cpp_object:
        raise ValueError("AFM-FORM-REGION: expected tags on the solution mesh.")
    domains = get_integration_domains(kind, tags, [side.subdomain_id()])
    if not domains or not domains[0][1].size:
        raise ValueError("AFM-FORM-REGION: no exterior facets selected.")
    return {kind: [(1, domains[0][1])]}
