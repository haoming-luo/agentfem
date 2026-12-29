# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Two-node Kirchhoff strip and straight-sided shells of revolution."""
from math import pi

import numpy as np
import ufl
from dolfinx import fem

from .core import OperatorForm


def _coordinate(mesh):
    V = fem.functionspace(mesh, ("DG", 1))
    xi = fem.Function(V, name="local_fraction")
    xi.x.array[V.dofmap.list] = V.element.interpolation_points[:, 0]
    return xi


def _hermite(x, h, dw, A, B):
    """Correction to the chord, slope and curvature for forms and read-back."""
    correction = -h*x*(1-x)*((1-x)*A - x*B)
    slope = dw - (1-x)*(1-3*x)*A + x*(2-3*x)*B
    curvature = ((4-6*x)*A + (2-6*x)*B)/h
    return correction, slope, curvature


def _kinematics(v, x, axisymmetric):
    """Linear tangential and cubic normal displacement, rotation = -w'."""
    domain = ufl.domain.extract_unique_domain(v)
    J = ufl.Jacobian(domain)[:, 0]
    h = ufl.sqrt(ufl.dot(J, J))
    tangent = J/h
    normal = ufl.as_vector([tangent[1], -tangent[0]])
    u = ufl.as_vector([v[0], v[1]])
    du = ufl.grad(u)*tangent
    dw = ufl.dot(normal, du)
    delta = ufl.dot(ufl.grad(v[2]), J)
    # Endpoint discrepancies between the chord and the two nodal slopes.
    A = v[2] - x*delta + dw
    B = v[2] + (1-x)*delta + dw
    correction, slope, curvature = _hermite(x, h, dw, A, B)
    corrected = u + correction*normal
    e = ufl.dot(tangent, du)
    if axisymmetric:
        r = ufl.SpatialCoordinate(domain)[0]
        return corrected, slope, (e, corrected[0]/r), (curvature, tangent[0]*slope/r)
    return corrected, slope, (e, 0.), (curvature, 0.)


def _section(pair, E, nu, t, axisymmetric):
    a, b = pair
    if not axisymmetric:
        return E*t*a, 0.
    return E*t*(a+nu*b)/(1-nu**2), E*t*(b+nu*a)/(1-nu**2)


def _resultants(field, e, k, E, nu, t, axisymmetric, layer_radius):
    if not layer_radius:
        return _section(e, E, nu, t, axisymmetric), _section(k, E, nu, t**3/12., axisymmetric)
    # At offset z, the circumference ratio q=1+a*z multiplies the volume
    # and divides hoop strain. Integrate q*(es-z*ks)^2 + 2*nu*(es-z*ks)*
    # (et-z*kt) + (et-z*kt)^2/q. I is integral(z^2/q) by 3-point Gauss.
    domain = ufl.domain.extract_unique_domain(field)
    J = ufl.Jacobian(domain)[:, 0]
    a = J[1] / (ufl.sqrt(ufl.dot(J, J))*ufl.SpatialCoordinate(domain)[0])
    H = t**3/12.
    I = H/(1.-.15*(a*t)**2)
    C = E/(1.-nu**2)
    bend = I*(k[1]+a*e[1])
    N = C*(t*(e[0]+nu*e[1])-a*H*k[0]), C*(t*(e[1]+nu*e[0])+a*bend)
    M = C*H*(k[0]+nu*k[1]-a*e[0]), C*(nu*H*k[0]+bend)
    return N, M


def _check(trial, test):
    space = trial.ufl_function_space()
    d = space.mesh
    el = space.ufl_element()
    if (test.ufl_function_space() != space or d.topology.dim != 1 or d.geometry.dim != 2
            or d.ufl_domain().ufl_coordinate_element().embedded_superdegree != 1
            or el.family_name != "P" or el.discontinuous or el.embedded_superdegree != 1
            or el.reference_value_shape != (3,)):
        raise ValueError("Use a 3-component continuous P1 vector on straight intervals in 2D.")
    return d


def _check_radius(d, thickness=None):
    from mpi4py import MPI

    radii = d.geometry.x[:, 0]
    invalid = np.any(radii < 0.) or np.any(np.all(radii[d.geometry.dofmaps[0]] == 0., axis=1))
    if thickness is not None:
        ends = d.geometry.x[d.geometry.dofmaps[0], :2]
        chord = ends[:, 1]-ends[:, 0]
        nearest = ends[:, :, 0].min(axis=1) + .5*(1-np.sqrt(.6))*abs(chord[:, 0])
        bad = 2*nearest*np.linalg.norm(chord, axis=1) <= thickness*abs(chord[:, 1])
        if d.comm.allreduce(bool(bad.any()), op=MPI.LOR):
            raise ValueError("Nonpositive layer radius at a meridian quadrature station.")
    if d.comm.allreduce(bool(invalid), op=MPI.LOR):
        raise ValueError("Shell radius must be nonnegative and cannot vanish along a full element.")


def line_shell_operator(trial, test, *, young, poisson, thickness, axisymmetric=False,
                        layer_radius=False, name="K_line_shell"):
    """Elastic planar strip (unit width, free lateral contraction) or full revolution.

    Nodal unknowns: two translations then in-plane rotation. Radii are x[0].
    Moments use the local normal (tangent_y, -tangent_x). Use
    symmetry-compatible constraints on the axis. No shear deformation.
    For revolution, layer_radius=True uses each fibre's circumference in
    both hoop strain and virtual work (3 thickness points, straight facets).
    Pressure remains on the midsurface. The default uses thin-shell radii.
    """
    from ..backends._coefficients import live_scalars

    d = _check(trial, test)
    E, nu, t = map(float, (young, poisson, thickness))
    if (not isinstance(axisymmetric, bool) or not np.isfinite([E, nu, t]).all()
            or min(E, t) <= 0 or not -1 < nu < .5):
        raise ValueError("Require positive finite E and thickness, -1 < nu < .5 and a boolean axisymmetry.")
    if not isinstance(layer_radius, bool) or (layer_radius and not axisymmetric):
        raise ValueError("layer_radius is a boolean option for shells of revolution only.")
    if axisymmetric:
        _check_radius(d, t if layer_radius else None)
    data = dict(young=E, poisson=nu, thickness=t, axisymmetric=axisymmetric)
    if layer_radius:
        data["layer_radius"] = True
    E, nu, t = live_scalars(trial, E, nu, t)
    xi = _coordinate(d)
    _, _, e, k = _kinematics(trial, xi, axisymmetric)
    _, _, de, dk = _kinematics(test, xi, axisymmetric)
    N, M = _resultants(trial, e, k, E, nu, t, axisymmetric, layer_radius)
    factor = 2*pi*ufl.SpatialCoordinate(d)[0] if axisymmetric else 1.
    density = sum(N[i]*de[i]+M[i]*dk[i] for i in range(2))
    return OperatorForm(name=name, kind="line_shell", role="matrix", family="elastic_shell",
                        expression=factor*density*ufl.dx(degree=5), metadata=data)


def line_shell_load(test, *, traction=None, pressure=None, outward_from=None, on=None,
                    axisymmetric=False, name="line_load"):
    """Global traction or dead pressure per midsurface area, including nodal moments.

    Positive pressure acts away from the given point, independent of the
    interval ordering (same convention as dkt_pressure). Use a cell region
    for a partial load. The point cannot lie on any loaded segment's line.
    """
    from mpi4py import MPI
    from ..mesh import CellRegion

    d = _check(test, test)
    if not isinstance(axisymmetric, bool):
        raise TypeError("axisymmetric must be boolean.")
    if axisymmetric:
        _check_radius(d)
    measure = ufl.dx(degree=5)
    data = {"axisymmetric": axisymmetric}
    if on is not None:
        if not isinstance(on, CellRegion) or on.domain is not d:
            raise ValueError("Select a cell region on this mesh.")
        measure = on.measure(metadata={"quadrature_degree": 5})
        data["region"] = on.summary()
    if (pressure is None) == (traction is None) or (pressure is None) != (outward_from is None):
        raise ValueError("Supply either traction or pressure with outward_from.")
    if pressure is not None:
        origin = np.asarray(outward_from, dtype=float)
        if origin.shape != (2,) or not np.isfinite(origin).all() or not np.isfinite(float(pressure)):
            raise ValueError("Supply a finite scalar pressure and a finite 2D origin.")
        edges = d.geometry.dofmaps[0]
        if on is not None:
            edges = edges[on.cell_tags.find(on.tag)]
        ends = d.geometry.x[edges, :2]-origin
        chord = ends[:,1]-ends[:,0]
        normal = np.stack((chord[:,1],-chord[:,0]), axis=1)
        hint = ends.mean(axis=1)
        scale = np.linalg.norm(normal, axis=1)*np.linalg.norm(hint, axis=1)
        invalid = abs(np.sum(normal*hint,axis=1)) <= 256*np.finfo(float).eps*scale
        if not d.comm.allreduce(len(ends)) or d.comm.allreduce(bool(invalid.any()), op=MPI.LOR):
            raise ValueError("Empty region or ambiguous pressure direction.")
        J = ufl.Jacobian(d)[:,0]
        n = ufl.as_vector([J[1],-J[0]])/ufl.sqrt(ufl.dot(J,J))
        side = ufl.SpatialCoordinate(d)-fem.Constant(d,origin)
        traction = fem.Constant(d,float(pressure))*ufl.sign(ufl.dot(n,side))*n
        data.update(pressure=float(pressure),outward_from=origin.tolist())
    if isinstance(traction, (tuple, list, np.ndarray)):
        for v in traction:
            if isinstance(v, (float, int, np.number)) and not np.isfinite(v):
                raise ValueError("Traction components must be finite.")
    q = ufl.as_vector(traction)
    if q.ufl_shape != (2,):
        raise ValueError("Supply both in-plane load components.")
    # A literal zero vector otherwise erases the test space from the UFL form.
    if isinstance(q, ufl.constantvalue.Zero):
        q = fem.Constant(d, np.zeros(2))
    v = _kinematics(test, _coordinate(d), axisymmetric)[0]
    factor = 2*pi*ufl.SpatialCoordinate(d)[0] if axisymmetric else 1.
    return OperatorForm(name=name, kind="line_shell_load", role="vector", family="elastic_shell",
                        expression=factor*ufl.dot(q, v)*measure, metadata=data)


def strip_geometric(trial, test, force):
    d = _check(trial, test)
    if not np.isfinite(float(force)) or float(force) == 0:
        raise ValueError("Specify a finite nonzero axial force per width, compression negative.")
    # A uniform axial force is an equilibrium solution only on a straight strip.
    from mpi4py import MPI
    xy = d.geometry.x[:, :2]
    low = min(d.comm.allgather(min(map(tuple, xy), default=(np.inf, np.inf))))
    high = max(d.comm.allgather(max(map(tuple, xy), default=(-np.inf, -np.inf))))
    dx, dy = np.subtract(high, low)
    error = (xy-low) @ np.array([dy, -dx])
    if not (dx or dy) or d.comm.allreduce(
            bool(np.any(np.abs(error) > 1.e-10*(dx*dx+dy*dy))), op=MPI.LOR):
        raise ValueError("Uniform axial buckling requires a straight strip.")
    x = _coordinate(d)
    slopes = [_kinematics(a, x, False)[1] for a in (trial, test)]
    return OperatorForm(name="KG_strip", kind="line_shell_geometric", role="matrix",
                        expression=float(force)*slopes[0]*slopes[1]*ufl.dx(degree=4),
                        metadata={"axial_force": float(force)})
