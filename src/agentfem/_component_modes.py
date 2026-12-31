# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Small symmetric component modes with one matching interface.

All exterior support dofs must already be eliminated. No material-specific
or element-specific assumptions enter the dense reduction.
"""

from dataclasses import dataclass

import numpy as np


def _component_basis(K, M, count, target_frequency):
    from .dynamics import ModalBasis, solve_dense_modes, _orient_dense_modes
    from ._modal_search import _inverse_iteration

    if target_frequency is None:
        return solve_dense_modes(K, M, modes=count)
    from scipy.linalg import eigvalsh

    if count != 1 or not np.isfinite(target_frequency) or target_frequency < 0:
        raise ValueError("A component target_frequency needs one mode and a non-negative Hz value.")
    value, x = _inverse_iteration(K, M, (2*np.pi*target_frequency)**2)
    # Count the cluster in the reciprocal pencil: for low frequencies
    # this avoids losing precision against high axial/torsional modes.
    window = ((1.-1.e-8)/value, (1.+1.e-8)/value)
    if len(eigvalsh(M, K, subset_by_value=window)) != 1:
        raise ValueError("A targeted component frequency must isolate a single mode.")
    vectors, _ = _orient_dense_modes(x[:, None])
    a, b = K @ x, value*(M @ x)
    res = np.linalg.norm(a-b)/(np.linalg.norm(a)+np.linalg.norm(b))
    return ModalBasis(np.array([value]), vectors, np.array([res]),
                      {"selected_clusters_complete": True, "target_frequency": target_frequency,
                       "method": "inverse_iteration"})


@dataclass(frozen=True)
class ModalComponent:
    """A supported component in independent coordinates, before joining.

    The order of interface DOFs defines the common set of physical coordinates
    (including sign and units) across all components. 'free' releases only this
    interface during extraction; inertia relief of unsupported bodies is not
    included. All retained internal coordinates have zero interface trace.
    A target frequency (Hz) selects a single isolated mode by inverse iteration.
    """

    stiffness: np.ndarray
    mass: np.ndarray
    interface_dofs: tuple[int, ...]
    retained_modes: int
    interface: str = "fixed"
    target_frequency: float | None = None

    @classmethod
    def from_step(cls, step, *, interface_point, interface="fixed", max_free_dofs=2048):
        """Assemble a serial supported component with a single nodal interface.

        Keep the joining point free in the input step. Its displacement and
        rotation components must use the same axes in every substructure.
        The step sets the retained mode count; the dense solve uses the
        lowest positive frequencies, not a target frequency.
        """
        from .kernel.dofs import locate_dofs
        from ._modal_search import _dense_step

        V, free, K, M = _dense_step(step, max_free_dofs)
        nodes = locate_dofs(V, interface_point)
        if len(nodes) != 1:
            raise ValueError("Select exactly one interface node per component.")
        bs = V.dofmap.index_map_bs
        trace = int(nodes[0]) * bs + np.arange(bs)
        if not np.all(np.isin(trace, free)):
            raise ValueError("Keep every interface DOF free in the component step.")
        return cls(
            K, M,
            tuple(map(int, np.searchsorted(free, trace))), step.modes, interface
        )

    def projection(self):
        """Craig–Bampton or free-interface modes with static attachment."""
        from .dynamics import _positive_integer

        if np.iscomplexobj(self.stiffness) or np.iscomplexobj(self.mass):
            raise ValueError("Dense component modes require real matrices.")
        K, M = [np.asarray(a, dtype=float) for a in (self.stiffness, self.mass)]
        if (K.ndim != 2 or K.shape != M.shape or K.shape[0] != K.shape[1]
                or any(not np.isfinite(a).all() or not np.allclose(a, a.T, rtol=1e-11, atol=1e-12)
                       for a in (K, M))):
            raise ValueError("Component stiffness and mass must be finite symmetric square matrices.")
        boundary = np.asarray(self.interface_dofs)
        if (boundary.ndim != 1 or not boundary.size or boundary.dtype.kind not in "iu"
                or np.min(boundary) < 0 or np.max(boundary) >= len(K)
                or len(np.unique(boundary)) != boundary.size):
            raise ValueError("Interface must identify distinct valid component DOFs.")
        internal = np.setdiff1d(np.arange(len(K)), boundary)
        count = _positive_integer(self.retained_modes, name="retained_modes")
        if count > len(internal):
            raise ValueError("Retain at most as many modes as internal DOFs.")
        if self.interface not in {"fixed", "free"}:
            raise ValueError("Interface must be 'fixed' or 'free'.")
        try:
            np.linalg.cholesky(K)
            np.linalg.cholesky(M)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Supported components require positive definite stiffness and mass.") from exc
        # Static extension is independent of interface treatment. For an
        # anchored component its span is also that of the attachment modes.
        T = np.zeros((len(K), len(boundary)+count))
        T[boundary, :len(boundary)] = np.eye(len(boundary))
        ii = np.ix_(internal, internal)
        static = np.linalg.solve(K[ii], -K[np.ix_(internal, boundary)])
        T[internal, :len(boundary)] = static
        if self.interface == "fixed":
            basis = _component_basis(K[ii], M[ii], count, self.target_frequency)
            modes = basis.modes
        else:
            basis = _component_basis(K, M, count, self.target_frequency)
            modes = basis.modes[internal] - static @ basis.modes[boundary]
        if not basis.metadata["selected_clusters_complete"]:
            raise ValueError("Increase retained modes to avoid truncating a repeated component mode.")
        if np.linalg.matrix_rank(modes) < count:
            raise ValueError("Insufficient independent internal modes after interface projection.")
        T[internal, len(boundary):] = modes
        return T


def solve_component_modes(components, *, modes, target_frequency=None):
    """Join small dense components at one shared interface and recover local shapes.

    Returns a mass-normalized ModalBasis with stacked component DOFs (including
    both interface traces). Residuals are for the reduced system, not a claim
    of accuracy in omitted modes. Compare against a full solve and refine
    retained counts; this is not a sparse or distributed backend.
    """
    from .dynamics import ModalBasis, _positive_integer

    parts = tuple(components)
    if len(parts) < 2 or not all(isinstance(c, ModalComponent) for c in parts):
        raise ValueError("Expected at least two ModalComponent objects.")
    projections = [c.projection() for c in parts]
    nb = len(parts[0].interface_dofs)
    if any(len(c.interface_dofs) != nb for c in parts):
        raise ValueError("The joined components must have equal interface dimensions.")
    n = nb + sum(c.retained_modes for c in parts)
    K, M = np.zeros((n,n)), np.zeros((n,n))
    maps = []
    offset = nb
    for part, T in zip(parts, projections):
        ids = np.r_[0:nb, offset:offset + part.retained_modes]
        offset += part.retained_modes
        maps.append(ids)
        for assembled, block in ((K, part.stiffness), (M, part.mass)):
            reduced = T.T @ block @ T
            # Roundoff in static constraint modes can leave unequal tiny
            # off-diagonals; the input was already checked for symmetry.
            assembled[np.ix_(ids, ids)] += (reduced + reduced.T)*.5
    count = _positive_integer(modes, name='modes')
    basis = _component_basis(K, M, count, target_frequency)
    local = np.vstack([T @ basis.modes[ids] for T,ids in zip(projections,maps)])
    return ModalBasis(basis.eigenvalues, local, basis.residual_norms,
                      {**basis.metadata, "reduction": "component_modes",
                       "interface_conditions": [c.interface for c in parts],
                       "component_targets_hz": [c.target_frequency for c in parts],
                       "interface_size": nb, "reduced_size": n,
                       "retained_modes": [c.retained_modes for c in parts],
                       "component_sizes": [len(T) for T in projections],
                       "residual_definition": "reduced_relative_backward_error",
                       "orientation_convention": "largest_reduced_component_positive"})
