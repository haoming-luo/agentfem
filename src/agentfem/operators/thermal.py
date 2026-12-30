# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Steady conduction in orthotropic solids and flat thermal shells."""

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from .. import fields, forms
from ..kernel import dofs
from ..materials import MaterialFrame
from .core import OperatorForm, flux_vector, heat_source_vector, robin_source_vector


def _tensor(domain, conductivity, frame):
    dim = domain.geometry.dim
    values = np.asarray(conductivity, dtype=float)
    if values.shape != (dim,) or not np.all(np.isfinite(values) & (values > 0.)):
        raise ValueError("One finite positive principal conductivity per axis is required.")
    if not isinstance(frame, MaterialFrame) or frame.dimension != dim or frame.evolution != "fixed":
        raise ValueError("Use a fixed MaterialFrame matching the spatial dimension.")
    return fem.Constant(domain, frame.to_global(np.diag(values))), {
        "principal_conductivity": values.tolist(), "frame": frame.as_dict()}


def _require_cells(measure, domain):
    if (not isinstance(measure, ufl.Measure) or measure.integral_type() != "cell"
            or measure.ufl_domain() not in (None, domain.ufl_domain())):
        raise ValueError("Use a cell measure on this mesh, not a boundary measure.")


def orthotropic_conduction(temperature, *, conductivity, frame, measure=ufl.dx):
    """Scalar temperature with a fixed two- or three-dimensional material basis."""
    d = temperature.space.mesh
    if temperature.value.ufl_shape or d.topology.dim != d.geometry.dim:
        raise ValueError("Use a scalar temperature on a full-dimensional mesh.")
    _require_cells(measure, d)
    k, data = _tensor(d, conductivity, frame)
    expression = forms._gradient_product(
        ufl.inner(k*ufl.grad(temperature.trial), ufl.grad(temperature.test)), measure)
    return OperatorForm("K_orthotropic", expression, "orthotropic_conduction",
                        role="matrix", family="conduction", metadata=data)


def nodal_heat_source(domain, *, direction, stations, values, degree=1):
    """Interpolate a continuous P1/P2 axial profile onto scalar temperature nodes.

    Stations are signed projections onto the unit direction. Consecutive spans
    share their last/first node. For P2 specify [start, interior, end, ...].
    Align span boundaries to mesh facets for exact reproduction. Unlike a
    region-restricted density, shared source nodes contribute on both sides.
    """
    axis = np.asarray(direction, dtype=float)
    s, q = np.asarray(stations, dtype=float), np.asarray(values, dtype=float)
    if (axis.shape != (domain.geometry.dim,) or not np.all(np.isfinite(axis))
            or not np.isclose(np.linalg.norm(axis), 1., atol=1.e-10, rtol=0.)):
        raise ValueError("Supply a unit direction in the mesh coordinate system.")
    if (type(degree) is not int or degree not in (1, 2) or s.ndim != 1 or len(s) <= degree
            or (len(s)-1) % degree or q.shape != s.shape or not np.all(np.isfinite([s, q]))
            or not np.all(np.diff(s) > 0.)):
        raise ValueError("Require increasing stations and equal-length finite P1 or P2 samples.")
    source = fields.scalar_unknown(domain, name="Heat_source", degree=degree)
    x = source.space.tabulate_dof_coordinates()[:, :len(axis)] @ axis
    eps = 1.e-12*max(abs(s[0]), abs(s[-1]), 1.)
    if domain.comm.allreduce(bool(np.any((x < s[0]-eps) | (x > s[-1]+eps))), op=MPI.LOR):
        raise ValueError("Source stations must cover the domain without extrapolation.")
    idx = degree*np.searchsorted(s[degree:-1:degree], x)
    density = source.value.x.array
    density[:] = 0.
    for a in range(degree+1):
        basis = np.ones_like(x)
        for b in range(degree+1):
            if b != a:
                basis *= (x-s[idx+b])/(s[idx+a]-s[idx+b])
        density[:] += basis*q[idx+a]
    source.value.x.scatter_forward()
    return source.value


def heat_power(step):
    """Net heat entering a solved steady problem, opposite its strong reactions.

    Requires a partition-of-unity temperature basis and no unresolved forcing
    on free DOFs. With several essential boundaries this returns their net.
    """
    if (not getattr(getattr(step, "study", None), "is_heat_transfer", False)
            or step.study.analysis != "linear_static"):
        raise ValueError("Expected a steady linear heat transfer Step.")
    if getattr(step.problem, "last_solve_info", None) is None:
        raise RuntimeError("Solve the heat Step before reading its power.")
    if getattr(step.problem, "mpc_constraint", None) is not None:
        raise ValueError("Heat power from strong reactions does not cover MPCs.")
    residual = step.reaction_field()
    return -float(residual.function_space.mesh.comm.allreduce(dofs.owned_array(residual).sum()))


def _shell_rejection(model, target, K, F):
    """Keep mixed systems opt-in; do not swallow scalar heat assignments."""
    if (model.study.dimension != 3 or model.domain is not target.space.mesh
            or len(target.component_names) != 3 or model.study.assumption == "axisymmetric"):
        return "Use three named scalar temperatures on this model's flat 3D midsurface."
    if model.loads or model.materials or model.boundary_models or model.eigenstrains:
        return "Supply all shell heat conduction, exchange and loads explicitly in K and F."
    for op, role, args in ((K, "matrix", (target.test, target.trial)), (F, "vector", (target.test,))):
        if (not isinstance(op, OperatorForm) or op.role != role
                or op.expression.arguments() != args):
            return "Provide explicit shell K and F on the same mixed temperature target."
    terms = [K.summary()]
    found = False
    while terms:
        term = terms.pop()
        if (term["operation"] == "sum"
                and term["metadata"].get("operand_count") != len(term["parts"])):
            return "Use declared thermal shell operators, not raw UFL terms."
        if term["operation"] == "primitive":
            if term["kind"] == "thermal_shell":
                if term["metadata"].get("bottom_middle_top") != target.component_names:
                    return "Thermal shell temperature names or order disagree."
                found = True
            elif term["kind"] != "robin_boundary_operator":
                return "Compose thermal shell conduction with shell face convection only."
        terms.extend(child["operator"] for child in term["parts"])
    return None if found else "Explicit K must include ThermalShell.conduction()."


class ThermalShell:
    """Flat shell on a 3D midsurface with quadratic through-thickness temperature.

    Supply a mixed_scalar_unknown in bottom, middle, top order. Frame columns
    are the two in-plane material axes and the positive thickness direction.
    All face loads are per midsurface area and use a cell measure, not ds.
    """

    def __init__(self, temperature, *, thickness, conductivity, frame):
        d = temperature.space.mesh
        if (d.topology.dim != 2 or d.geometry.dim != 3
                or temperature.kind != "mixed_scalar" or len(temperature.component_names) != 3):
            raise ValueError("Require three named scalar temperatures on a 2D surface in 3D.")
        h = float(thickness)
        if not np.isfinite(h) or h <= 0.:
            raise ValueError("Require finite positive thickness.")
        k, data = _tensor(d, conductivity, frame)
        positions = d.geometry.x @ frame.basis[:, 2]
        hi = d.comm.allreduce(positions.max(initial=-np.inf), op=MPI.MAX)
        lo = d.comm.allreduce(positions.min(initial=np.inf), op=MPI.MIN)
        if hi-lo > 1.e-10*max(h, abs(hi), abs(lo), 1.):
            raise ValueError("Require a flat midsurface normal to the third frame axis.")
        self._domain = d
        self._trial, self._test = ufl.split(temperature.trial), ufl.split(temperature.test)
        self._h = fem.Constant(d, h)
        self._data = {**data, "thickness": h, "bottom_middle_top": temperature.component_names}
        self._k = k
        self._kn = fem.Constant(d, float(conductivity[2]))

    def conduction(self, *, measure=ufl.dx):
        """Exact integrals of the quadratic basis products and derivative products."""
        _require_cells(measure, self._domain)
        mass = ((4, 2, -1), (2, 16, 2), (-1, 2, 4))
        grad = ((7, -8, 1), (-8, 16, -8), (1, -8, 7))
        density = sum(
            self._h/30.*mass[i][j]*ufl.inner(self._k*ufl.grad(u), ufl.grad(v))
            + self._kn/(3.*self._h)*grad[i][j]*u*v
            for i, u in enumerate(self._trial) for j, v in enumerate(self._test))
        return OperatorForm("K_thermal_shell", density*measure, "thermal_shell",
                            role="matrix", family="conduction", metadata=self._data)

    def _coefficient(self, value):
        if isinstance(value, (int, float, np.number)):
            if not np.isfinite(value):
                raise ValueError("Thermal loading must be finite.")
            return fem.Constant(self._domain, float(value))
        value = fields.unwrap(value)
        if (getattr(value, "ufl_shape", None) != ()
                or ufl.domain.extract_unique_domain(value) != self._domain.ufl_domain()):
            raise ValueError("Expected a scalar load on this midsurface.")
        return value

    def source(self, density, *, measure=ufl.dx):
        """Volume density constant through thickness, integrated consistently."""
        _require_cells(measure, self._domain)
        a, b, c = self._test
        return heat_source_vector(self._h*self._coefficient(density)/6.,
                                  a+4.*b+c, measure=measure)

    def _side(self, face):
        if face not in ("bottom", "top"):
            raise ValueError("Face must be 'bottom' or 'top'.")
        return 0 if face == "bottom" else 2

    def flux(self, value, *, face, measure=ufl.dx):
        """Positive heat flux enters the specified side."""
        _require_cells(measure, self._domain)
        return flux_vector(self._coefficient(value), self._test[self._side(face)], measure=measure)

    def convection(self, *, face, coefficient, ambient_temperature, measure=ufl.dx):
        """Return the paired Robin matrix and environment load on one side."""
        from ..forms import robin_form
        _require_cells(measure, self._domain)
        i = self._side(face)
        if not np.isfinite(float(coefficient)) or float(coefficient) <= 0.:
            raise ValueError("Require a finite positive film coefficient.")
        film = self._coefficient(float(coefficient))
        ambient = self._coefficient(ambient_temperature)
        matrix = OperatorForm("K_face", robin_form(film, self._trial[i], self._test[i], measure),
                              "robin_boundary_operator", role="matrix", family="robin_boundary")
        return matrix, robin_source_vector(self._test[i], film, ambient, measure=measure)
