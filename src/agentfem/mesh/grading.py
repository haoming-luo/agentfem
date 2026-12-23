# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Local mesh-size control on an explicit, caller-owned Gmsh model."""

from contextlib import ExitStack
from math import isfinite
from numbers import Integral, Real


def generate_graded_gmsh(
    *, point_tags, size_min, size_max, distance_max, distance_min=0.0, dimension=2
):
    """Generate a mesh graded by distance to synchronized CAD point tags.

    Call on the meshing rank, in a fresh, dedicated Gmsh model, before
    import_gmsh_model. Use the same length units throughout. Existing mesh
    elements or fields are refused. Do not combine with size callbacks,
    transfinite constraints or concurrent Gmsh work. The caller owns the
    geometry, physical groups and session; discard a model after failure.

    Sizes are targets, not bounds on the generated edge lengths. Returns
    the requested sizing record for inclusion in numerical evidence.
    """
    from . import require_gmsh

    if type(dimension) is not int or dimension not in (2, 3):
        raise ValueError("Generate a 2D or 3D mesh.")
    tags = tuple(point_tags)
    if (
        not tags
        or any(
            isinstance(i, bool) or not isinstance(i, Integral) or i <= 0 for i in tags
        )
        or len(set(tags)) != len(tags)
    ):
        raise ValueError("Expected unique positive CAD point tags.")
    tags = sorted(map(int, tags))
    if (
        any(
            isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v)
            for v in (size_min, size_max, distance_min, distance_max)
        )
        or not 0 < size_min < size_max
        or not 0 <= distance_min < distance_max
    ):
        raise ValueError(
            "Require 0 < size_min < size_max and 0 <= distance_min < distance_max."
        )
    gmsh = require_gmsh()
    if not gmsh.isInitialized():
        raise RuntimeError("Initialize a dedicated Gmsh model first.")
    model = gmsh.model
    if model.getDimension() != dimension or not model.getEntities(dimension):
        raise ValueError("Synchronize the CAD model and check its dimension.")
    known = {tag for _, tag in model.getEntities(0)}
    if not known.issuperset(tags):
        raise ValueError("Unknown point tags on this synchronized Gmsh model.")
    fields = model.mesh.field
    if len(fields.list()) or len(model.mesh.getElementTypes()):
        raise ValueError("Use a fresh Gmsh model without previous fields or elements.")

    # Gmsh t10: the background size competes with geometry sources, a global
    # clip and a scale factor. Never leak these process-wide settings.
    options = {
        "Mesh.MeshSizeMin": float(size_min),
        "Mesh.MeshSizeMax": float(size_max),
        "Mesh.MeshSizeFactor": 1.0,
        "Mesh.MeshSizeFromPoints": 0.0,
        "Mesh.MeshSizeFromCurvature": 0.0,
        "Mesh.MeshSizeExtendFromBoundary": 0.0,
    }
    with ExitStack() as restore:
        for key, value in options.items():
            restore.callback(gmsh.option.setNumber, key, gmsh.option.getNumber(key))
            gmsh.option.setNumber(key, value)
        distance = fields.add("Distance")
        restore.callback(fields.remove, distance)
        fields.setNumbers(distance, "PointsList", tags)
        threshold = fields.add("Threshold")
        restore.callback(fields.remove, threshold)
        fields.setNumber(threshold, "InField", distance)
        fields.setNumber(threshold, "SizeMin", float(size_min))
        fields.setNumber(threshold, "SizeMax", float(size_max))
        fields.setNumber(threshold, "DistMin", float(distance_min))
        fields.setNumber(threshold, "DistMax", float(distance_max))
        fields.setAsBackgroundMesh(threshold)
        restore.callback(fields.setAsBackgroundMesh, -1)
        model.mesh.generate(dimension)

    return {
        "kind": "gmsh_point_distance_threshold",
        "dimension": dimension,
        "point_tags": tags,
        "size_min": float(size_min),
        "size_max": float(size_max),
        "distance_min": float(distance_min),
        "distance_max": float(distance_max),
    }
