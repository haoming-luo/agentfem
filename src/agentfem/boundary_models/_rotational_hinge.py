# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""A single grounded hinge on an otherwise linear frame or beam."""

from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class HingeEquilibrium:
    """An ordinary static Step with the equilibrated beam-side angle imposed."""
    step: object
    branch: int
    rotation: float
    moment: float


@dataclass(frozen=True, kw_only=True)
class TabulatedRotationalHinge:
    """Monotone moment versus total rotation; mirror for negative loading.

    The first slope describes the *existing* elastic compliance. Only the
    additional rotation is inserted in series. One grounded rotational DOF
    on a serial linear structure; no softening, unloading or extrapolation.
    Angles in radians, moments in the same units as the beam operator.
    """
    on: object
    component: int
    rotations: tuple[float, ...]
    moments: tuple[float, ...]

    def __post_init__(self):
        a, m = np.asarray(self.rotations), np.asarray(self.moments)
        if (a.ndim != 1 or a.shape != m.shape or len(m) < 3 or
                any(x.dtype.kind not in "iuf" or not np.isfinite(x).all()
                    or x[0] != 0 or np.any(x[1:] <= x[:-1]) for x in (a,m))):
            raise ValueError("Use strictly increasing rotation and moment arrays from zero.")
        if isinstance(self.component, bool) or not isinstance(self.component, Integral):
            raise TypeError("Select an integer rotational component.")
        if getattr(self.on,"domain",None) is None:
            raise ValueError("Select an endpoint region.")
        object.__setattr__(self, "rotations", tuple(map(float,a)))
        object.__setattr__(self, "moments", tuple(map(float,m)))
        extra = self.additional_rotations
        if not np.isfinite(extra).all() or np.any(np.diff(extra[1:]) <= 0):
            raise ValueError("Post-yield rotation must exceed the initial elastic compliance.")

    @property
    def additional_rotations(self):
        rot = np.asarray(self.rotations) - np.asarray(self.moments)*(self.rotations[1]/self.moments[1])
        rot[1] = 0.
        return rot

    def equilibrium(self, model, *, target, K, F, previous_moment=0., solver_options=None):
        """Condense one support by two linear probes and exact segment intersection.

        Pass the previous signed support moment at subsequent stations to
        detect unloading. The returned Step still needs solve_result(); its
        reaction includes all applied loads. Probe solutions never become
        the accepted field. The Step's work describes the linear subsystem.
        """
        from .. import constraints
        from ..kernel.dofs import locate_component_dofs

        model.study.require(physics="solid_mechanics",analysis="linear_static")
        domain = target.space.mesh
        if (domain.topology.dim != 1 or domain.comm.size != 1 or
                getattr(self.on,"domain",None) is not domain):
            raise ValueError("A serial line mesh and an endpoint on the same mesh are required.")
        if (domain.geometry.dim, target.space.dofmap.index_map_bs, self.component) not in (
                (2,3,2),(3,6,3),(3,6,4),(3,6,5)):
            raise ValueError("Select Rz on a planar frame or Rx/Ry/Rz on a spatial beam.")
        roles = ("planar_frame",) if domain.geometry.dim == 2 else (
            "timoshenko_beam","euler_bernoulli_beam")
        if getattr(K,"kind",None) not in roles:
            raise ValueError("Use a declared frame or beam stiffness with rotational DOFs.")
        ids = locate_component_dofs(target.space,self.component,self.on)
        if len(ids) != 1:
            raise ValueError("Select exactly one endpoint rotation.")
        dof = int(ids[0])
        if any(dof in c.bc.dof_indices()[0] for c in constraints.dirichlet_constraints(model.constraints)):
            raise ValueError("Hinge rotation must not already be prescribed.")
        if not np.isscalar(previous_moment) or not np.isfinite(previous_moment):
            raise ValueError("Provide the previous signed moment.")

        def build(owner, angle):
            bc = constraints.fixed(target,on=self.on,components=self.component,value=angle,name="hinge")
            return owner.step(target=target,K=K,F=F,constraints=[*model.constraints,bc],
                              solver_options=solver_options)

        def reaction(angle):
            trial = build(replace(model,steps=[]),angle)
            trial.solve()
            return float(trial.reaction_field().x.array[dof])

        previous = target.value.x.array.copy()
        moment = np.asarray(self.moments)
        extra = self.additional_rotations
        tol = 1.e-10*moment[-1]
        try:
            fixed = reaction(0.)
            stiffness = 0.
            if abs(fixed) > moment[1]:
                # The remaining structure can redistribute load; the fixed
                # support reaction is not generally the hinge moment.
                stiffness = (reaction(extra[-1])-fixed)/extra[-1]
                if stiffness*extra[-1] < -tol:
                    raise ValueError("Negative structural stiffness at hinge.")
            levels = moment + max(stiffness,0.)*extra
            if not np.isfinite(levels).all() or not np.isfinite(fixed) or abs(fixed) > levels[-1]+tol:
                raise ValueError("Demand outside tabulated hinge envelope.")
            demand = min(abs(fixed),levels[-1])
            branch = max(0,int(np.searchsorted(levels,demand))-1)
            angle = -float(np.sign(fixed)*np.interp(demand,levels,extra))
            support = float(np.sign(fixed)*np.interp(demand,levels,moment))
            if previous_moment and np.sign(previous_moment)*support < abs(previous_moment)-tol:
                raise ValueError("Unloading requires a cyclic hinge law.")
        finally:
            target.value.x.array[:] = previous
        return HingeEquilibrium(build(model,angle),branch,angle,support)
