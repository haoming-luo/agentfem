# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Spacing for structured axes and local mesh-size control on Gmsh models."""

from contextlib import ExitStack
from math import isfinite
from numbers import Integral, Real


def geometric_axis(start, stop, divisions, *, spacing):
    """Grade an axis by nominal spacing at each end, with a fixed cell count.

    For interval length L and nominal end sizes (a, b), consecutive widths
    have ratio r satisfying sqrt(r) - 1/sqrt(r) = (b-a)/L. Normalize the
    geometric sum to L. The count is fixed, so a and b set the bias only;
    they are not prescribed first and last widths. Equal sizes give a uniform
    grid. Use graded_axis instead for piecewise power-law grading.
    """
    import numpy as np

    if isinstance(divisions, bool) or not isinstance(divisions, Integral) or divisions < 1:
        raise ValueError("Use a positive integer division count.")
    first, last = spacing
    values = (start, stop, first, last)
    if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in values):
        raise ValueError("Supply finite real endpoints and spacings.")
    start, stop, first, last = map(float, values)
    length = stop - start
    if length <= 0 or not isfinite(length) or min(first, last) <= 0:
        raise ValueError("Use an increasing finite span and positive end spacings.")
    n = int(divisions)
    # expm1 keeps the normalized sum accurate even for nearly equal sizes.
    with np.errstate(over="ignore", under="ignore"):
        ratio = np.exp(2.0 * np.arcsinh((0.5 * (last - first)) / length))
    if ratio == 1.0 or n == 1:
        axis = np.linspace(start, stop, n + 1)
    elif not np.isfinite(ratio) or ratio == 0:
        raise ValueError("Grading ratio is outside the representable range.")
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            log_ratio = np.log(ratio)
            axis = start + length * np.expm1(np.arange(n + 1) * log_ratio) / np.expm1(n * log_ratio)
        axis[0], axis[-1] = start, stop
    if not np.isfinite(axis).all() or not np.all(np.diff(axis) > 0):
        raise ValueError("Grading collapsed a span; check scale, end spacings and division count.")
    return axis


def _structured_grid(create, comm, bounds, cells, cell_type, end_spacing):
    """Use native partitioning and topology; change only requested axes."""
    import numpy as np
    from collections.abc import Mapping

    from agentfem import _mpi_collectives

    # Keep the ordinary serial constructor allocation-free. In MPI compare
    # only input data, never gather the per-axis coordinates or local points.
    if comm.size == 1 and end_spacing is None:
        return create(comm, bounds, cells, cell_type=cell_type)
    axes = "xyz"[:len(cells)]
    nodes, inputs = {}, {}
    error = identity = None
    try:
        if end_spacing is not None:
            if not isinstance(end_spacing, Mapping) or not set(end_spacing) <= set(axes):
                raise ValueError(f"end_spacing needs a mapping with axis names from {axes}.")
            for name, pair in end_spacing.items():
                i = axes.index(name)
                inputs[i] = tuple(pair)
                nodes[i] = geometric_axis(bounds[0][i], bounds[1][i], cells[i], spacing=inputs[i])
        identity = (tuple(map(tuple, bounds)), tuple(cells), str(cell_type),
                    tuple(sorted(inputs.items())))
    except (IndexError, ValueError, TypeError, OverflowError) as exc:
        error = str(exc)
    local = error, identity
    reports = _mpi_collectives.object_allgather(comm, local) if comm.size > 1 else [local]
    for reason, _ in reports:
        if reason:
            raise ValueError(f"Invalid structured grid or end_spacing: {reason}")
    if any(params != identity for _, params in reports):
        raise ValueError("Each rank must specify the same structured grid and end_spacing.")
    if nodes:
        bounds = [p.copy() for p in bounds]
        for i in nodes:
            bounds[0][i], bounds[1][i] = 0., cells[i]
    domain = create(comm, bounds, cells, cell_type=cell_type)
    # Build on 0..n so logical coordinates are exact. No ordering assumption
    # about the distributed geometry array, and ghost vertices use the same map.
    for i, axis in nodes.items():
        x = domain.geometry.x[:, i]
        x[:] = axis[np.rint(x).astype(np.intp)]
    return domain


def graded_axis(stations, divisions, *, bias, power=2.0):
    """Construct an increasing coordinate axis with explicit breaks and spacing.

    Each span has its own positive division count and bias: 'start' clusters
    at the lower station, 'end' at the upper one, 'uniform' does neither.
    For example, bias=('end', 'start') grades both sides toward an interface.
    These are geometry intervals, not interpolation orders.
    """
    import numpy as np

    x = np.asarray(stations, dtype=float)
    counts, sides = tuple(divisions), tuple(bias)
    if (x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or not np.all(np.diff(x) > 0)
            or len(counts) != len(x) - 1 or len(sides) != len(counts)):
        raise ValueError("Supply increasing finite stations with one count and bias per span.")
    if not isinstance(power, Real) or isinstance(power, bool) or not isfinite(power) or power <= 1:
        raise ValueError("Grading power must be finite and greater than one.")
    parts = []
    for a, b, n, side in zip(x[:-1], x[1:], counts, sides, strict=True):
        if not isinstance(n, Integral) or isinstance(n, bool) or n <= 0:
            raise ValueError("Each span requires a positive integer division count.")
        if side == "end":
            # Use the endpoint as origin to retain a small distance to the
            # graded end; for a zero start, scale the normalized coordinates.
            t = np.linspace(1., 0., n+1)**power
            segment = b * (1.-t) if a == 0. else b - (b-a) * t
        elif side == "start":
            segment = a + (b-a) * np.linspace(0., 1., n+1)**power
        elif side == "uniform":
            segment = np.linspace(a, b, n+1)
        else:
            raise ValueError("Choose start, end or uniform for each bias.")
        segment[0] = a
        parts.append(segment[:-1])
    axis = np.concatenate([*parts, x[-1:]])
    if not np.isfinite(axis).all() or not np.all(np.diff(axis) > 0):
        raise ValueError("Grading collapsed a span; check scale, power and division counts.")
    return axis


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
