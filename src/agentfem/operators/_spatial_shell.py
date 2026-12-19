# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Integrate 3-D rigid tools at material points of a finite-rotation shell."""

from hashlib import sha256
import json

import numpy as np
import ufl

from .. import loads
from ..boundary_models.shell_surface import ToolProjector
from ..boundary_models.contact_work import _translation_work
from ..boundary_models._surface_response import face_response
from ..constitutive.quadrature import QuadratureField, _QuadratureExpressionEvaluator


def _field(domain, name, shape):
    return QuadratureField.create(domain, name=name, degree=4, value_shape=shape)


class _Face:
    def __init__(self, shell, pair, test):
        self.pair = pair
        self.projector = ToolProjector(pair)
        self.domain = domain = shell.section.domain
        self.offset = shell.section.thickness * (0.5 if pair.side == "top" else -0.5)
        self.face = face = shell.face_position(signed_offset=self.offset)
        self.force = _field(domain, "face_traction", (3,))
        self.anchor = _field(domain, "face_trial", (3,))
        self.jac = _field(domain, "face_tangent", (3, 3))
        self.evaluate = _QuadratureExpressionEvaluator.create(face, self.anchor, value_shape=(3,))
        self.measure = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 4})
        # The update is external to UFL. This affine expansion is evaluated at
        # its own anchor. Derivative of the virtual face gives the moment term.
        traction = self.force.function + self.jac.function * (face - self.anchor.function)
        self.work = ufl.dot(traction, ufl.derivative(face, shell.state, test)) * self.measure
        points = len(self.anchor.points)
        cells = np.arange(len(self.anchor.values) // points)
        if pair.region is not None:
            from ..mesh import CellRegion

            if not isinstance(pair.region, CellRegion) or pair.region.domain is not domain:
                raise ValueError(f"{pair.name}: select a cell region on the shell mesh.")
            cells = np.unique(pair.region.cell_tags.find(pair.region.tag))
            if not len(cells):
                raise ValueError(f"{pair.name}: empty shell region.")
        self.index = (cells[:, None] * points + np.arange(points)).ravel()
        self.weights = self.anchor.owned_physical_weights()[self.index]
        self.cells = domain.topology.original_cell_index[self.index // points]
        self.q = self.index % points
        from ..constitutive.quadrature import _material_record

        self.identity = sha256(
            json.dumps(
                [pair.summary(), self.offset, shell.z.tolist(), _material_record(shell.section.material)],
                sort_keys=True,
                allow_nan=False,
            ).encode()
        )
        for a in (self.cells, self.q, self.weights, domain.geometry.x, domain.geometry.dofmaps[0]):
            self.identity.update(np.ascontiguousarray(a).tobytes())
        self.identity = self.identity.hexdigest()

    def assign(self, field, values):
        if len(self.index) == field.point_count:
            field.assign(values)
        else:
            complete = np.zeros((field.point_count, *field.value_shape))
            complete[self.index] = values
            field.assign(complete)

    def trial(self, time, old, *, initial=False):
        x = self.evaluate.evaluate()
        position = self.pair.position(time)
        state, K = face_response(self.projector, x[self.index], position, old)
        if not initial:
            self.assign(self.force, state["traction"])
            self.assign(self.jac, K)
            self.anchor.assign(x)
        force = self.weights @ state["traction"]
        work = (
            0.0
            if initial
            else float(old["work"] + _translation_work(old["force"], force, old["position"], position))
        )
        state.update(force=force, work=np.asarray(work), position=position)
        if not np.isfinite(force).all() or not np.isfinite(work) or not np.isfinite(K).all():
            raise ValueError(f"{self.pair.name}: nonfinite trial contact.")
        return state

    def review(self, state):
        selected = np.flatnonzero(~state["outside"])
        gaps = state["gap"][selected]
        i = selected[np.argmin(gaps)] if selected.size else None
        return dict(
            name=self.pair.name,
            side=self.pair.side,
            offset=self.offset,
            points=len(self.index),
            outside=int(state["outside"].sum()),
            minimum_gap=None if i is None else float(state["gap"][i]),
            minimum_at=None if i is None else state["x"][i].tolist(),
            penetrating=int((gaps < 0).sum()),
            area="reference_midsurface",
            initial_penetration_limit=self.pair.initial_penetration_limit,
        )

    def check(self, state):
        detail = self.review(state)
        gap = detail["minimum_gap"]
        if gap is not None and gap < -self.pair.initial_penetration_limit - 1.0e-12:
            raise ValueError(
                f"{self.pair.name}: initial interference {detail}; check tool normals, units and gap."
            )


class SpatialShellEquilibrium:
    """One transaction for all pairs. No accepted state changes during line search."""

    spatial = True
    tool_travel = None
    time_controls = ()

    def __init__(self, shell, pairs, test):
        if shell.section.domain.comm.size != 1 or shell._reference_position is not None:
            raise ValueError("Spatial shell tools require one rank and a flat initial sheet.")
        self.shell = shell
        self.contacts = {b.name: _Face(shell, b, test) for b in pairs}
        self.work = sum(f.work for f in self.contacts.values())
        self._revision = None
        if shell._spatial_states:
            self._previous()
            if set(shell._spatial_states) == set(self.contacts):
                self._revision = shell._revision

    def _previous(self):
        shell = self.shell
        if shell._spatial_states and set(shell._spatial_states) != set(self.contacts):
            raise ValueError(
                "Changed spatial tool names. Release the previous stage before changing tools."
            )
        previous = {}
        for name, face in self.contacts.items():
            saved = shell._spatial_states.get(name)
            if saved is None:
                # A predictor may already have been applied by the load path.
                field = shell.state.x.array
                temp = field.copy()
                try:
                    field[:] = shell._accepted_state.x.array
                    row = face.trial(shell.accepted_time, None, initial=True)
                finally:
                    field[:] = temp
                face.check(row)
            else:
                identity, row = saved
                if identity != face.identity or len(row["x"]) != len(face.index):
                    raise ValueError(f"{name}: changed shell surface, mesh, law or motion on restart.")
                if not np.allclose(
                    row["position"], face.pair.position(shell.accepted_time), atol=1.0e-12, rtol=0.0
                ):
                    raise ValueError(f"{name}: tool pose differs at checkpoint.")
            previous[name] = row
        return previous

    def preflight(self):
        previous = self._previous()
        return {name: f.review(previous[name]) for name, f in self.contacts.items()}

    def advance(self, work, bcs, *, time, dt, options):
        shell = self.shell
        previous = self._previous()
        pending = {}
        projection_error = None

        def update():
            nonlocal projection_error
            try:
                for name, face in self.contacts.items():
                    pending[name] = face.identity, face.trial(time, previous[name])
            except ValueError as exc:
                projection_error = exc
                raise

        try:
            iterations = shell.solve_increment(
                work, bcs, time=time, dt=dt, options=options, update_faces=update
            )
        except Exception as exc:
            # petsc4py can wrap a Python callback failure as error 101.
            if projection_error is not None and projection_error is not exc:
                raise ValueError(str(projection_error)) from exc
            raise
        shell._spatial_states = pending
        shell._tool_travels.clear()
        shell._contact_history.release_except(())
        self._revision = shell._revision
        return iterations

    def _accepted(self, name):
        if self._revision != self.shell._revision or name not in self.shell._spatial_states:
            raise ValueError("Read contact from the step that accepted the current state.")
        return self.contacts[name], self.shell._spatial_states[name][1]

    def contact_work(self, name):
        return float(self._accepted(name)[1]["work"])

    def samples(self, name):
        face, data = self._accepted(name)
        return dict(
            cell=face.cells.copy(),
            point=face.q.copy(),
            weight=face.weights.copy(),
            **{k: v.copy() for k, v in data.items() if k not in ("work", "force", "position")},
        )

    def frozen_contact_load(self, name):
        face, data = self._accepted(name)
        field = _field(face.domain, "released_traction", (3,))
        face.assign(field, data["traction"])
        return loads.shell_face_traction(
            field.function,
            signed_offset=face.offset,
            domain=face.domain,
            measure=face.measure,
            name=f"Release {name}",
        )
