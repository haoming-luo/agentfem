# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Private shell-section consumer of the existing quadrature transaction."""

import numpy as np

from ._surface_material import integrate_surface_section, _reduce_batch, _flat_array_sections
from .quadrature import (
    MaterialQuadratureState, QuadratureField, QuadratureTransaction,
    save_portable_quadrature_state, load_portable_quadrature_state,
)
from .user_material import MaterialPointInput, _real_material_array
from .._trial_failures import MaterialReturnError


class SectionTrialRejected(RuntimeError):
    """An uncommitted section trial failed and all layers rolled back."""


class SectionReturnFailure(SectionTrialRejected):
    """Every failing rank reported a constitutive convergence failure."""

    def __init__(self, failures):
        self.failures = failures
        first = failures[0]
        super().__init__(
            f"Material return did not converge on rank {first['rank']}, "
            f"cell {first['cell']}, in-plane point {first['point']}, "
            f"layer {first['section_point']} (residual {first['replay']['residual_inf']:.6g})."
        )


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
        self._trial_replay = self._accepted_replay = None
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

    def _rest_tangent(self, dt):
        """Use one reference section for an identical, flat, undeformed blank.

        This tangent determines the exact restart identity of an initial mass
        plan. Do not switch its arithmetic with optional native availability.
        """
        from ._hill48 import HillPointMaterial
        from .finite_strain_plasticity import FiniteStrainJ2Logarithmic

        if type(self.material) not in (HillPointMaterial, FiniteStrainJ2Logarithmic):
            return False
        eye = np.eye(3)
        if not (self.transaction.committed["F"].values == eye).all():
            return False
        points = []
        for layer in self.layers:
            data = layer.committed_state_vectors()
            if not len(data) or not (data == data[0]).all():
                return False
            points.append(MaterialPointInput(eye, eye, dt, dt, (), data[0],
                                             state_schema=self.material.state_schema))
        response = integrate_surface_section(self.material, points, thickness=self.thickness,
                                             offset=self.offset, relative_tolerance=1.e-13)
        count = self.reference_field.point_count
        for name, values in (("resultants", response.resultants.ravel()), ("tangent", response.tangent)):
            self.transaction.trial[name].assign(np.broadcast_to(values, (count, *values.shape)))
        return True

    def _prepare_affine(self, g, *, time, dt):
        """Freeze the pre-update inputs for integration and optional replay."""
        integrate = getattr(self.material, "_affine_sections", None)
        count = self.reference_field.point_count
        if (not callable(integrate) or self.domain.comm.size != 1 or not count
                or g.shape != (count, 2, 3, 2) or g.dtype != np.float64
                or not np.isfinite([time, dt]).all() or dt <= 0.):
            return None
        from .._orientation import positive_finite_determinants
        from .._small_matrix import determinants_3x3
        from ._surface_material import _section_rule
        old_f = self.transaction.committed["F"].values.reshape(-1, 3, 3)
        # Large rigid rotations leave det(F) unchanged, but defeat a
        # near-identity test. Use the screened batch determinant only for
        # well-scaled histories far from zero. Keep the original admission
        # (including LU) for extreme, invalid or marginal gradients.
        if (not (old_f.max() <= 16. and old_f.min() >= -16.)
                or not np.all(determinants_3x3(old_f) > .125)):
            if not positive_finite_determinants(old_f).all():
                return None
        old = np.stack([layer.committed_state_vectors() for layer in self.layers], axis=1)
        z, weights, _ = _section_rule(len(self.layers), self.thickness, self.offset)
        repaired = 0

        def repair(ids):
            from .material_array_batch import MaterialPointArrayBatchInput
            nonlocal repaired
            repaired = len(ids)
            # Keep the full thickness rule and its exact layer order.
            x = g[ids, None, 0] + z[None, :, None, None]*g[ids, None, 1]
            try:
                n = self.material._surface_normal_guess(x, old[ids])
                F = np.concatenate((x, n[..., None]), axis=-1)
                request = MaterialPointArrayBatchInput(
                    old_f.reshape(old.shape[:2]+(3, 3))[ids].reshape(-1, 3, 3),
                    F.reshape(-1, 3, 3), old[ids].reshape(-1, old.shape[-1]),
                    self.material.state_schema, time, dt, properties=())
                return _flat_array_sections(self.material, request, len(z),
                                            self.thickness, self.offset, 1.e-13)
            except (ValueError, RuntimeError):
                # Recover the original cell, point and layer via the normal
                # diagnostic path. No compacted index can reach the user.
                return None

        def job(pool=None, *, linearize=True):
            extra = {} if linearize else {"linearize": False}
            response = integrate(g, old, z, weights, pool, repair=repair, **extra)
            if response is None or not all(np.isfinite(a).all() for a in response if a is not None):
                return None
            return response, count - repaired

        return job

    def _try_affine(self, g, *, time, dt, pool=None, linearize=True):
        job = self._prepare_affine(g, time=time, dt=dt)
        if job is None:
            return False
        result = job(pool, linearize=linearize)
        if result is None:
            return False
        response, self._fused_points = result
        self._assign_trial(*response)
        self._trial_replay = job if response[2] is None else None
        return True

    def update(self, gradients, *, time, dt, parameters=(), relative_tolerance=1e-13,
               reference_maps=None):
        """Evaluate every layer before publishing any trial coefficient.

        A local material failure is coordinated before quadrature assignment,
        so ranks enter the same rollback and no peer waits inside a scatter.
        """
        count, layer_count = self.reference_field.point_count, len(self.layers)
        old_F = self.transaction.committed["F"].values
        old_states = [layer.committed_state_vectors() for layer in self.layers]
        problem = None
        start = 0
        try:
            gradients = _real_material_array(gradients,label="section gradients")
            if gradients.shape != (count, layer_count, 3, 3):
                raise ValueError("Section gradients must match visible points and thickness layers.")
            if reference_maps is not None and np.shape(reference_maps) != (count, layer_count, 2, 2):
                raise ValueError("Section reference maps must match visible points and layers.")
            guess = getattr(self.material,"_surface_normal_guess",None)
            if callable(guess) and count:
                # The signed volume of three columns needs no per-point LU.
                det = np.einsum("...i,...i->...", np.cross(gradients[...,0], gradients[...,1]),
                                gradients[...,2])
                if not np.isfinite(det).all() or np.any(det<=0):
                    raise ValueError("Surface trial gradients must be finite and orientation preserving.")
                gradients = gradients.copy()
                gradients[...,2] = guess(gradients[...,:2],np.stack(old_states,axis=1))
            use_batch = callable(getattr(self.material,"update_batch",None))
            surface_only = callable(getattr(self.material, "_update_sheet_batch", None))
            if surface_only and reference_maps is not None:
                raise ValueError("This plane-stress material requires a flat reference chart.")
            use_arrays = reference_maps is None and (surface_only or
                         callable(getattr(self.material,"update_array_batch",None)))
            chunk = max(1, (2048 if use_arrays else 512)//layer_count) if use_batch or use_arrays else 1
            corrected = np.empty_like(gradients)
            resultants = np.empty((count,12))
            tangents = np.empty((count,12,12))
            states = np.empty((count,layer_count,self.material.state_schema.size))
            def make_point(p,i):
                return MaterialPointInput(old_F[p,i],gradients[p,i],time,dt,
                    parameters,old_states[i][p],state_schema=self.material.state_schema)

            for start in range(0,count,chunk):
                stop = min(start+chunk,count)
                if use_arrays:
                    from .material_array_batch import MaterialPointArrayBatchInput
                    history = np.stack([s[start:stop] for s in old_states],axis=1)
                    request = MaterialPointArrayBatchInput(old_F[start:stop].reshape(-1,3,3),
                        gradients[start:stop].reshape(-1,3,3),
                        history.reshape((stop-start)*layer_count,self.material.state_schema.size),
                        self.material.state_schema,time,dt,properties=parameters)
                    (corrected[start:stop],resultants[start:stop],tangents[start:stop],
                     states[start:stop]) = _flat_array_sections(self.material,request,layer_count,
                        self.thickness,self.offset,relative_tolerance)
                    continue
                requests = [make_point(p,i) for p in range(start,stop) for i in range(layer_count)]
                reduced = (_reduce_batch(self.material,requests,relative_tolerance,
                    fresh_point=lambda j,base=start: make_point(base+j//layer_count,j%layer_count),
                    gradients=gradients[start:stop].reshape(-1,3,3)) if use_batch else None)
                for k in range(0,len(requests),layer_count):
                    p = start+k//layer_count
                    section = integrate_surface_section(self.material,requests[k:k+layer_count],
                        thickness=self.thickness,offset=self.offset,relative_tolerance=relative_tolerance,
                        _reduced=None if reduced is None else reduced[k:k+layer_count],
                        reference_maps=None if reference_maps is None else reference_maps[p])
                    resultants[p],tangents[p] = section.resultants.ravel(),section.tangent
                    for i,point in enumerate(section.point_responses):
                        corrected[p,i],states[p,i] = point.deformation_gradient,point.material_response.state_new
        except MaterialReturnError as exc:
            # Each adapter has undone its own compaction (active lanes,
            # native fallback). Points and layers are one-based for output.
            cell = point = layer = original = None
            if exc.point_id is not None:
                idx, j = divmod(exc.point_id, layer_count)
                cell, q = divmod(start + idx, len(self.reference_field.points))
                point, layer = q + 1, j + 1
                keys = getattr(self.domain.topology, "original_cell_index", None)
                if keys is not None and 0 <= cell < len(keys):
                    original = int(keys[cell])
            problem = dict(rank=self.domain.comm.rank, cell=cell, original_cell_index=original,
                           point=point, section_point=layer, replay=exc.replay)
        except Exception as exc:
            problem = f"{type(exc).__name__}: {exc}"
        failures = [(rank, issue) for rank, issue in enumerate(self.domain.comm.allgather(problem))
                    if issue is not None]
        if failures:
            self.rollback()
            fatal = [f"rank {i}: {x}" for i, x in failures if isinstance(x, str)]
            if fatal:
                raise SectionTrialRejected("Section update rejected collectively: " + "; ".join(fatal))
            raise SectionReturnFailure([issue for _, issue in failures])
        self._assign_trial(corrected, resultants, tangents, states)
        self._trial_replay = None
        self._fused_points = 0

    def _assign_trial(self, corrected, resultants, tangents, states):
        for i,layer in enumerate(self.layers):
            layer.assign_trial_state_vectors(states[:,i])
        for name,values in (("F",corrected),("resultants",resultants),("tangent",tangents)):
            if values is not None:
                self.transaction.trial[name].assign(values)

    def commit(self):
        self.transaction.commit()
        self._accepted_replay = self._trial_replay

    def rollback(self):
        self.transaction.rollback()
        self._trial_replay = self._accepted_replay

    def _complete_tangent(self):
        # A stopped run must expose the last *accepted* derivative even if
        # the next force-only trial failed. Its pre-update history is unique.
        if self._accepted_replay is None:
            return
        result = self._accepted_replay()
        if result is None or result[0][2] is None:
            raise RuntimeError("Could not reconstruct the last explicit section tangent.")
        F, forces, tangent, state = result[0]
        current = self.transaction.committed
        if (not np.array_equal(F, current["F"].values)
                or not np.array_equal(forces, current["resultants"].values)
                or any(not np.array_equal(state[:,i], layer.committed_state_vectors())
                       for i, layer in enumerate(self.layers))):
            raise RuntimeError("Explicit section replay differs from accepted history.")
        current["tangent"].assign(tangent)
        if self._trial_replay is self._accepted_replay:
            self.transaction.trial["tangent"].assign(tangent)
            self._trial_replay = None
        self._accepted_replay = None

    def snapshot(self):
        self._complete_tangent()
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

    def _section_variable(self, variable, point):
        if type(point) is not int or not 1 <= point <= len(self.layers):
            raise ValueError(f"Section point must be an integer from 1 to {len(self.layers)}.")
        layer = self.layers[point-1].committed
        if variable not in layer:
            raise ValueError(f"Unknown section variable {variable!r}; choose from {sorted(layer)}.")
        return layer[variable]

    def _output_selection(self, selected):
        selection = {}
        for variable, points in ({} if selected is None else selected).items():
            selection[variable] = tuple(points)
            seen = set()
            for point in selection[variable]:
                self._section_variable(variable, point)
                if point in seen:
                    raise ValueError(f"Duplicate shell output field {variable}_SP{point}.")
                seen.add(point)
        return selection

    def accepted_section_field(self, variable, *, point):
        """One-based Gauss point, averaged over each parameter-mesh cell only."""
        state = self._section_variable(variable, point)
        xi = float(np.polynomial.legendre.leggauss(len(self.layers))[0][point-1])
        field = state.cell_average(name=f"{variable}_SP{point}")
        return field, {"variable": variable, "section_point": point, "section_points": len(self.layers),
                       "rule": "gauss_legendre", "xi": xi,
                       "reference_offset": self.offset + .5*self.thickness*xi,
                       "recovery": "parameter_mesh_cell_average"}

    def restore(self, snapshot):
        self.transaction.restore(snapshot)
        self._accepted_replay = self._trial_replay = None

    def save(self, path):
        return save_portable_quadrature_state(path, self, material=self.material)

    def load(self, path):
        load_portable_quadrature_state(path, self, material=self.material)


__all__ = ()
