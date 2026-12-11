# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Private shell-section consumer of the existing quadrature transaction."""

import numpy as np

from ._surface_material import integrate_surface_section, _reduce_batch
from .quadrature import (
    MaterialQuadratureState, QuadratureField, QuadratureTransaction,
    save_portable_quadrature_state, load_portable_quadrature_state,
)
from .user_material import MaterialPointInput


class SurfaceSectionQuadrature:
    """Layer histories, corrected F and resultants committed as one unit.

    No global shell solver is provided. Geometry supplies F at each visible
    surface/layer point in its declared orthonormal reference frame. Time and
    external fields remain the owning procedure's responsibility.
    """

    def __init__(self, domain, material, *, thickness, layers=5, offset=0., degree=2):
        if isinstance(layers, bool) or not isinstance(layers, int) or layers < 2:
            raise ValueError("Section layers must be an integer >= 2.")
        if not np.isfinite([thickness, offset]).all() or thickness <= 0:
            raise ValueError("Section thickness must be positive and offset finite.")
        self.domain, self.material = domain, material
        self.thickness, self.offset = float(thickness), float(offset)
        self.degree, self.scheme = degree, "default"
        first = MaterialQuadratureState.create(domain, material.state_schema, degree=degree)

        def independent_fields(fields):
            # Same mesh and quadrature on every layer: new coefficients, not
            # new distributed dofmaps (each dofmap owns MPI communicators).
            return {key: QuadratureField(field.function.copy(), field.points,
                                         field.weights, field.value_shape)
                    for key, field in fields.items()}

        self.layers = (first,) + tuple(MaterialQuadratureState(material.state_schema,
            independent_fields(first.committed), independent_fields(first.trial),
            degree, self.scheme) for _ in range(1, layers))
        self.reference_field = self.layers[0].reference_field
        self.measure = self.layers[0].measure
        count = self.reference_field.point_count
        committed, trial = {}, {}
        for i, state in enumerate(self.layers):
            for name in state.committed:
                committed[f"layer_{i}_{name}"] = state.committed[name]
                trial[f"layer_{i}_{name}"] = state.trial[name]
        for name, shape in (("F", (layers, 3, 3)), ("resultants", (12,)), ("tangent", (12, 12))):
            for fields, suffix in ((committed, ""), (trial, "_trial")):
                field = QuadratureField.create(domain, name=name+suffix, value_shape=shape, degree=degree)
                initial = np.zeros((count, *shape))
                if name == "F":
                    initial[:] = np.eye(3)
                field.assign(initial)
                fields[name] = field
        self.transaction = QuadratureTransaction(committed, trial,
            schema="agentfem.private-surface-section.v1",
            metadata={"material_state_schema": {
                "material": material.state_schema.summary(),
                "thickness": self.thickness, "offset": self.offset,
                "layers": layers, "integration": "gauss_legendre",
                "gradient_convention": "orthonormal_reference_tangent_columns",
            }})

    def update(self, gradients, *, time, dt, parameters=(), relative_tolerance=1e-13,
               reference_maps=None):
        """Evaluate every layer before publishing any trial coefficient.

        A local material failure is coordinated before quadrature assignment,
        so ranks enter the same rollback and no peer waits inside a scatter.
        """
        count, layer_count = self.reference_field.point_count, len(self.layers)
        old_F = self.transaction.committed["F"].values
        old_states = [layer.committed_state_vectors() for layer in self.layers]
        responses, problem = [], None
        try:
            gradients = np.asarray(gradients, dtype=float)
            if gradients.shape != (count, layer_count, 3, 3):
                raise ValueError("Section gradients must match visible points and thickness layers.")
            if reference_maps is not None and np.shape(reference_maps) != (count, layer_count, 2, 2):
                raise ValueError("Section reference maps must match visible points and layers.")
            guess = getattr(self.material,"_surface_normal_guess",None)
            if callable(guess) and count:
                det = np.linalg.det(gradients)
                if not np.isfinite(det).all() or np.any(det<=0):
                    raise ValueError("Surface trial gradients must be finite and orientation preserving.")
                gradients = gradients.copy()
                gradients[...,2] = guess(gradients[...,:2],np.stack(old_states,axis=1))
            use_batch = callable(getattr(self.material,"update_batch",None))
            chunk = max(1,512//layer_count) if use_batch else 1
            def make_point(p,i):
                return MaterialPointInput(old_F[p,i],gradients[p,i],time,dt,
                    parameters,old_states[i][p],state_schema=self.material.state_schema)

            for start in range(0,count,chunk):
                stop = min(start+chunk,count)
                requests = [make_point(p,i) for p in range(start,stop) for i in range(layer_count)]
                reduced = (_reduce_batch(self.material,requests,relative_tolerance,
                    fresh_point=lambda j,base=start: make_point(base+j//layer_count,j%layer_count),
                    gradients=gradients[start:stop].reshape(-1,3,3)) if use_batch else None)
                for k in range(0,len(requests),layer_count):
                    p = start+k//layer_count
                    responses.append(integrate_surface_section(self.material,requests[k:k+layer_count],
                        thickness=self.thickness,offset=self.offset,relative_tolerance=relative_tolerance,
                        _reduced=None if reduced is None else reduced[k:k+layer_count],
                        reference_maps=None if reference_maps is None else reference_maps[p]))
        except Exception as exc:
            problem = f"{type(exc).__name__}: {exc}"
        failures = self.domain.comm.allgather(problem)
        if any(failures):
            self.rollback()
            raise RuntimeError("Section update rejected collectively: " +
                               "; ".join(f"rank {i}: {x}" for i, x in enumerate(failures) if x))
        for i, layer in enumerate(self.layers):
            values = np.array([r.point_responses[i].material_response.state_new for r in responses])
            layer.assign_trial_state_vectors(values.reshape(count, self.material.state_schema.size))
        self.transaction.trial["F"].assign(np.array([
            [p.deformation_gradient for p in r.point_responses] for r in responses
        ]).reshape(count, layer_count, 3, 3))
        self.transaction.trial["resultants"].assign(np.array([r.resultants for r in responses]).reshape(count, 12))
        self.transaction.trial["tangent"].assign(np.array([r.tangent for r in responses]).reshape(count, 12, 12))

    def commit(self):
        self.transaction.commit()

    def rollback(self):
        self.transaction.rollback()

    def snapshot(self):
        return self.transaction.snapshot()

    def accepted_normal_thickness(self):
        """Integrated layer spacing, in reference length units, at each point.

        Project each accepted transverse column onto its own current layer
        normal. Not a tool gap, face-position update, or global Z stretch.
        """
        F = self.transaction.committed["F"].values
        area = np.cross(F[..., :, 0], F[..., :, 1])
        jac = np.linalg.norm(area,axis=-1)
        volume = np.einsum("...i,...i->...",area,F[..., :, 2])
        if not np.isfinite(volume).all() or not np.isfinite(jac).all() or np.any(
                (jac <= 0.) | (volume <= 0.)):
            raise ValueError("Accepted layer gradients must have positive area and volume.")
        weights = np.polynomial.legendre.leggauss(len(self.layers))[1]
        return (.5*self.thickness)*((volume/jac) @ weights)

    def accepted_section_field(self, variable, *, point):
        """One-based Gauss point, averaged over each parameter-mesh cell only."""
        if type(point) is not int or not 1 <= point <= len(self.layers):
            raise ValueError(f"Section point must be an integer from 1 to {len(self.layers)}.")
        layer = self.layers[point-1].committed
        if variable not in layer:
            raise ValueError(f"Unknown section variable {variable!r}; choose from {sorted(layer)}.")
        xi = float(np.polynomial.legendre.leggauss(len(self.layers))[0][point-1])
        field = layer[variable].cell_average(name=f"{variable}_SP{point}")
        return field, {"variable": variable, "section_point": point, "section_points": len(self.layers),
                       "rule": "gauss_legendre", "xi": xi,
                       "reference_offset": self.offset + .5*self.thickness*xi,
                       "recovery": "parameter_mesh_cell_average"}

    def restore(self, snapshot):
        self.transaction.restore(snapshot)

    def save(self, path):
        return save_portable_quadrature_state(path, self, material=self.material)

    def load(self, path):
        load_portable_quadrature_state(path, self, material=self.material)


__all__ = ()
