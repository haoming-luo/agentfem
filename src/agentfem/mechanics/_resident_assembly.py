# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""One frozen assembly layout per contact search, shared by all material regions."""

from copy import deepcopy

import numpy as np

from ..boundary_models._resident_contact import bind_contact
from ..elements._local_assembly import NodalSum


class Assembly:
    """Rebuild geometry-dependent scatter and stability data as one unit."""

    def __init__(self, store, elements, modulus, xyz, interactions):
        xp, upload = store.xp, store.upload
        self.contact = contact = bind_contact(xp, upload, xyz, interactions)
        # Rayleigh bound with a frozen normal and regularized sliding. Not
        # a time accuracy guarantee or stability proof for changing geometry.
        omega = np.sqrt(elements.stiffness_factor * modulus
                        + 2 * (contact.stiffness_bound / elements.mass).max())
        damping = (contact.damping_bound / elements.mass).max()
        self.dt_limit = 2 / (np.hypot(omega, damping / 2) + damping / 2)
        if not np.isfinite(self.dt_limit) or self.dt_limit <= 0.:
            raise ValueError("Invalid elastic or penalty time-step bound.")
        incidence = np.concatenate((elements.incidence, contact.incidence))
        self.reduce = NodalSum(xp, upload, incidence, len(xyz))
        self.local = upload(np.zeros((len(incidence), 3))) if contact.pairs else None
        self.cut = len(elements.incidence)

    def assemble(self, internal, secondary, primary):
        if self.local is None:
            return self.reduce(internal)
        split = self.cut + len(secondary)
        self.local[:self.cut] = internal
        self.local[self.cut:split] = secondary
        self.local[split:] = primary
        return self.reduce(self.local)


class SearchWindows:
    """Optional refresh on accepted positions only. No host reads inside a window.

    The anchor is a checkpointed observation. Rejected windows, observer
    rollback and restore all use the last published anchor at the next call.
    The full displacement bound still applies throughout every increment.
    """

    def __init__(self, xyz, interactions):
        if not interactions:
            raise ValueError("Adaptive contact search requires contact pairs.")
        self.xyz = np.copy(xyz)
        self.pairs = deepcopy(interactions)
        self.nodes = np.unique(np.concatenate([np.asarray(pair[key]).ravel()
                                               for pair in self.pairs for key in ("faces", "query")]))
        self.origin = np.zeros((len(self.nodes), 3))
        self.origin.setflags(write=False)
        self.threshold = min(p["motion"] for p in self.pairs) / 2

    def prepare(self, body, last, dt, *, refresh):
        origin = last["search_origin"]
        displacement = last["u"][self.nodes]
        delta = displacement - origin
        if refresh and np.any((delta * delta).sum(axis=1) >= self.threshold**2):
            origin = displacement
            origin.setflags(write=False)
        if origin is not self.origin and not np.array_equal(origin, self.origin):
            current = self.xyz.copy()
            current[self.nodes] += origin
            candidate = Assembly(body.storage, body.elements, body.material.modulus_bound,
                                 current, self.pairs)
            if dt >= candidate.dt_limit:
                raise ValueError("Refreshed contact requires a smaller stable time increment.")
            body.replace_assembly(candidate)
            self.origin = origin
        return self.origin
