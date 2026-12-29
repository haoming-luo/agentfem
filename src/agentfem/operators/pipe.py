# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Small-rotation planar frames and pressure thrust on closed circular pipes."""

from dataclasses import dataclass
from math import pi

import numpy as np
import ufl
from dolfinx import fem

from ..mesh import BoundaryRegion, CellRegion, require_facet_tags
from .core import OperatorForm
from .line_shell import _check


def _strains(v):
    """Two translations and positive counterclockwise rotation per vertex."""
    J = ufl.Jacobian(ufl.domain.extract_unique_domain(v))[:, 0]
    t = J / ufl.sqrt(ufl.dot(J, J))
    n = ufl.as_vector((-t[1], t[0]))
    du = ufl.dot(ufl.grad(v), t)
    translation = ufl.as_vector((du[0], du[1]))
    return ufl.dot(translation, t), ufl.dot(translation, n) - v[2], du[2]


def _stiffness(trial, test, rigidities, name, *, reduction=1., data=None):
    values = np.asarray(rigidities, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Require three positive finite frame rigidities (EA, GA_s, EI).")
    coefficients = fem.Constant(trial.ufl_function_space().mesh, values)
    EA, GA, EI = (coefficients[i] for i in range(3))
    e, g, k = _strains(trial)
    de, dg, dk = _strains(test)
    # Only shear is integrated at the midpoint, to avoid P1/P1 shear locking.
    form = ((EA*e*de + EI*reduction*k*dk)*ufl.dx(degree=2)
            + GA*g*dg*ufl.dx(degree=0))
    return OperatorForm(
        name=name, kind="planar_frame", family="elastic_beam", role="matrix",
        expression=form, metadata={"rigidities": values.tolist(),
            "rigidity_order": ["EA", "GA_s", "EI"], "shear_integration": "one_point",
            "dof_order": ["Ux", "Uy", "Rz"], **(data or {})})


def planar_frame_operator(trial, test, *, rigidities, theory="timoshenko", name="K_frame"):
    """Frame stiffness on any 2D polyline with continuous P1 (Ux, Uy, Rz).

    Supply positive (EA, GA_s, EI) including the effective shear area. All
    rotations in radians; tangent follows each cell, not a fixed global axis.
    For theory="euler_bernoulli" supply (EA, EI) and use Hermite bending.
    """
    _check(trial, test)
    if theory == "euler_bernoulli":
        from .line_shell import _coordinate, _kinematics
        from ..backends._coefficients import live_scalars

        values = np.asarray(rigidities, dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("Supply positive finite EA and EI.")
        EA, EI = live_scalars(trial, *values)
        x = _coordinate(trial.ufl_function_space().mesh)
        _, _, e, k = _kinematics(trial, x, False)
        _, _, de, dk = _kinematics(test, x, False)
        return OperatorForm(
            name=name, kind="planar_frame", family="elastic_beam", role="matrix",
            expression=(EA*e[0]*de[0] + EI*k[0]*dk[0])*ufl.dx(degree=2),
            metadata={"rigidities": values.tolist(), "rigidity_order": ["EA", "EI"],
                      "theory": theory, "dof_order": ["Ux", "Uy", "Rz"]})
    if theory != "timoshenko":
        raise ValueError("Select timoshenko or euler_bernoulli.")
    return _stiffness(trial, test, rigidities, name)


def planar_frame_load(test, *, on=None, at=None, force=(0., 0.), moment=0., name="frame_load"):
    """Apply the given global (Fx, Fy) and CCW couple at selected ends or vertices."""
    domain = _check(test, test)
    if (at is None) == (on is None):
        raise ValueError("Choose either an end boundary or vertex coordinates.")
    if np.shape(force) != (2,) or np.ndim(moment) or not np.isfinite([*force, moment]).all():
        raise ValueError("Specify a finite two-component force and scalar moment.")
    wrench = list(map(float, (*force, moment)))
    if at is not None:
        from .._nodal import nodal_selection
        selected = nodal_selection(at=at)
        space, indices = selected._bind_space(test.ufl_function_space())
        load = fem.Function(space)
        rows = [i for i in indices if i >= 0]
        load.x.array.reshape(-1, 3)[rows] = wrench
        load.x.scatter_forward()
        return OperatorForm(name=name, kind="planar_frame_load", role="vector",
                            family="elastic_beam",
                            expression=ufl.dot(test, load)*ufl.dP(domain=domain),
                            metadata={"force": wrench[:2], "moment": wrench[2],
                                      "vertices": selected.summary()})
    if not isinstance(on, BoundaryRegion) or on.domain is not domain:
        raise ValueError("Select an end boundary on the frame mesh.")
    require_facet_tags(on.facet_tags, int(on.tag), comm=domain.comm)
    load = fem.Constant(domain, np.asarray(wrench))
    return OperatorForm(name=name, kind="planar_frame_load", role="vector",
                        family="elastic_beam", expression=ufl.dot(test, load)*on.measure,
                        metadata={"force": wrench[:2], "moment": wrench[2], "end": on.name})


@dataclass(frozen=True, kw_only=True)
class PlanarPipe:
    """Circular pipe on a polygonal centerline, with optional elbow regions.

    Supply bends as disjoint (mesh.CellRegion, centerline_radius) pairs. Only
    marked cells receive pressure-dependent flexibility and, by default,
    chord-corrected thrust (TUYKAR and FPELTU conventions). A kink alone does
    not imply ovalization. Uniform gauge pressure on closed ends is represented
    by axial virtual work; no wall stresses, follower forces or torsion.
    """

    young: float
    poisson: float
    outer_radius: float
    thickness: float
    pressure: float = 0.
    shear_factor: float = .5
    bends: tuple[tuple[CellRegion, float], ...] = ()

    def __post_init__(self):
        values = [self.young, self.poisson, self.outer_radius, self.thickness,
                  self.pressure, self.shear_factor]
        if (not np.isfinite(values).all() or self.young <= 0 or not -1 < self.poisson < .5
                or not 0 < self.thickness < self.outer_radius or self.pressure < 0
                or self.shear_factor <= 0):
            raise ValueError("Require E>0, -1<nu<.5, 0<thickness<outer_radius, "
                             "pressure>=0 and positive shear_factor.")
        bends = tuple((region, float(radius)) for region, radius in self.bends)
        if any(not isinstance(region, CellRegion) or not np.isfinite(radius)
               or radius <= self.outer_radius for region, radius in bends):
            raise ValueError("Bends require a cell region and radius larger than outer_radius.")
        object.__setattr__(self, "bends", bends)

    @property
    def inner_radius(self):
        return self.outer_radius - self.thickness

    @property
    def area(self):
        return pi * (self.outer_radius**2 - self.inner_radius**2)

    def _flexibility(self, radius):
        h = self.thickness
        rm = self.outer_radius - h/2
        pressure_term = (self.pressure*rm/(self.young*h)
                         * 6*(rm/h)**(4/3)*(radius/rm)**(1/3))
        return max(1., 1.65*rm**2/(h*radius)/(1 + pressure_term))

    def _factor(self, domain, *, for_pressure):
        """DG0 multiplier in actual local cell order, including nonuniform arcs."""
        if not self.bends:
            return 1.
        n = domain.topology.index_map(1).size_local
        points = domain.geometry.x[domain.geometry.dofmaps[0][:n]]
        lengths = np.linalg.norm(points[:, 1] - points[:, 0], axis=1)
        factors = np.ones(n)
        used = np.zeros(n, dtype=bool)
        for region, radius in self.bends:
            if region.domain is not domain:
                raise ValueError("Every bend must be on the frame mesh.")
            ids = region.cell_tags.find(region.tag)
            ids = ids[ids < n]
            ratio = lengths[ids] / (2*radius)
            invalid = np.any(used[ids]) or np.any((ratio <= 0) | (ratio >= 1))
            checks = domain.comm.allgather((len(ids), bool(invalid)))
            if not any(count for count, _ in checks) or any(bad for _, bad in checks):
                raise ValueError("Bends must be nonempty, disjoint and have 0 < chord < 2R.")
            used[ids] = True
            factors[ids] = (1/np.sqrt(1-ratio**2) if for_pressure
                            else 1/self._flexibility(radius))
        V = fem.functionspace(domain, ("DG", 0))
        field = fem.Function(V, name="thrust_factor" if for_pressure else "bending_factor")
        field.x.array[V.dofmap.list[:n, 0]] = factors
        field.x.scatter_forward()
        return field

    def _metadata(self):
        return {"young": self.young, "poisson": self.poisson,
                "outer_radius": self.outer_radius, "thickness": self.thickness,
                "shear_factor": self.shear_factor, "pressure": self.pressure,
                "bends": [{**region.summary(), "radius": r, "flexibility": self._flexibility(r)}
                          for region, r in self.bends]}

    def stiffness(self, trial, test, *, name="K_pipe"):
        """Timoshenko stiffness using the annulus and elbow flexibility."""
        domain = _check(trial, test)
        EA = self.young*self.area
        GA = self.shear_factor*EA/(2*(1+self.poisson))
        EI = EA*(self.outer_radius**2 + self.inner_radius**2)/4
        return _stiffness(trial, test, (EA, GA, EI), name,
                          reduction=self._factor(domain, for_pressure=False),
                          data=self._metadata())

    def pressure_load(self, test, *, chord_correction=True, name="pipe_thrust"):
        """Apply balanced end forces on every chord, including interior turns."""
        domain = _check(test, test)
        if not isinstance(chord_correction, bool):
            raise ValueError("chord_correction must be a boolean.")
        factor = self._factor(domain, for_pressure=True)
        # A Constant preserves the test space even for zero pressure.
        thrust = fem.Constant(domain, self.pressure*pi*self.inner_radius**2)
        load = thrust*(factor if chord_correction else 1.)*_strains(test)[0]*ufl.dx(degree=2)
        return OperatorForm(name=name, kind="pipe_pressure", family="elastic_beam",
                            role="vector", expression=load,
                            metadata={**self._metadata(), "chord_correction": chord_correction})


__all__ = ["PlanarPipe", "planar_frame_operator", "planar_frame_load"]
