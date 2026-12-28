# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Two independent displacement traces on one matching reference grid."""

from dataclasses import dataclass

import numpy as np
import ufl

from .core import OperatorForm


def _unit(vector, d, label):
    x = np.asarray(vector, dtype=float)
    if x.shape != (d,) or not np.isfinite(x).all() or not np.linalg.norm(x) > 0.:
        raise ValueError(f"{label} must be a finite nonzero {d}-vector.")
    return x / np.linalg.norm(x)


@dataclass(frozen=True)
class _ElasticJoint:
    pair: object
    frame: np.ndarray
    law: object
    normal_expansion: float
    measure: object

    def _side(self, vector, side):
        d = len(self.frame)
        if side not in ("negative", "positive"):
            raise ValueError("Select side='negative' or 'positive'.")
        offset = 0 if side == "negative" else d
        return ufl.as_vector([vector[i + offset] for i in range(d)])

    def trace(self, side):
        """UFL displacement on one side; coincident points have independent DOFs."""
        return self._side(self.pair.value, side)

    def _jump(self, vector):
        return self._side(vector, "positive") - self._side(vector, "negative")

    @property
    def jump(self):
        return self._jump(self.pair.value)

    @property
    def stiffness(self):
        """Integrate B_jump^T D B_jump, retaining both trace blocks."""
        d = len(self.frame)
        local = self.law.update(np.zeros((1, d))).tangent[0]
        matrix = ufl.as_matrix((self.frame @ local @ self.frame.T).tolist())
        form = ufl.inner(ufl.dot(matrix, self._jump(self.pair.trial)),
                         self._jump(self.pair.test)) * self.measure
        return OperatorForm("K_joint", form, "elastic_joint", role="matrix",
                            family="interface", metadata={
                                "trace_order": ["negative", "positive"],
                                "frame_columns": self.frame.T.tolist(),
                                "law": self.law.summary(),
                                "normal_expansion": self.normal_expansion,
                            })

    def traction_load(self, traction, *, side):
        """Applied uniform vector per reference area on just one trace."""
        vector = np.asarray(traction, dtype=float)
        if vector.shape != (len(self.frame),) or not np.isfinite(vector).all():
            raise ValueError("Provide one finite traction per spatial component.")
        form = ufl.dot(ufl.as_vector(vector.tolist()), self._side(self.pair.test, side))
        return OperatorForm("F_joint", form * self.measure, "joint_traction",
                            role="vector", family="interface", metadata={"side": side})

    def thermal_traction(self, temperature_change):
        """Positive equivalent traction K_n α_n ΔT n; not stress after relaxation."""
        from ..fields import unwrap

        dt = unwrap(temperature_change)
        if hasattr(dt, "ufl_shape"):
            domain = self.pair.space.mesh.ufl_domain()
            if dt.ufl_shape != () or ufl.domain.extract_unique_domain(dt) != domain:
                raise ValueError("Temperature change must be scalar on the joint mesh.")
        elif not np.isscalar(dt) or not np.isfinite(float(dt)):
            raise ValueError("Temperature change must be a finite scalar or field.")
        normal = ufl.as_vector(self.frame[:, 0].tolist())
        return self.law.normal_stiffness * self.normal_expansion * dt * normal

    def thermal_load(self, temperature_change):
        """Consistent equal and opposite thermal forces on the two traces."""
        form = ufl.dot(self.thermal_traction(temperature_change), self._jump(self.pair.test))
        return OperatorForm("F_joint_thermal", form * self.measure, "joint_thermal_load",
                            role="vector", family="interface")


def elastic_joint(pair, law, *, normal, tangent=None, normal_expansion=0., measure=ufl.dx):
    """Constant-frame planar joint, with a pair of displacement traces.

    On a matching line in 2D or surface in 3D use a vector_unknown of
    dimension 2*d, ordered (u-,u+). Apply constraints to either trace's
    components. Normal points from minus to plus. The optional tangent is
    the first material shear direction; the second is normal × tangent.
    Use a free opening per kelvin (length/K), not a bulk expansion coefficient.
    """
    from .._elastic_cohesive import ElasticCohesiveLaw
    from ..interfaces import _interface_frames

    if not isinstance(law, ElasticCohesiveLaw):
        raise TypeError("elastic_joint requires interfaces.elastic_cohesive(...).")
    domain = pair.space.mesh
    d = domain.geometry.dim
    if d not in (2, 3) or domain.topology.dim != d - 1 or pair.value.ufl_shape != (2*d,):
        raise ValueError("Use a matching codimension-one mesh and 2*d displacement components.")
    n = _unit(normal, d, "normal")
    if not np.isfinite(float(normal_expansion)):
        raise ValueError("normal_expansion must be finite.")
    if tangent is None and d == 3 and law.tangential_stiffness != law.second_tangential_stiffness:
        raise ValueError("Orthotropic shear requires an explicit first tangent.")
    frame = _interface_frames(n[None, :])[0]
    if tangent is not None:
        t = _unit(tangent, d, "tangent")
        if abs(n @ t) > 1.e-10:
            raise ValueError("First tangent must be perpendicular to the normal.")
        frame[:, 1] = t
        if d == 3:
            frame[:, 2] = np.cross(n, t)
    frame.setflags(write=False)
    return _ElasticJoint(pair, frame, law, float(normal_expansion), measure)
