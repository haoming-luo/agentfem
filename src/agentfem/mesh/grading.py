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


def graded_axis(stations, divisions=None, *, bias=None, power=None,
                intervals=None, arctan=None, uniform="direct"):
    """Grade each span of a structured coordinate axis. Choose one rule.

    * Power law: give increasing stations, positive integer divisions and
      bias per span: "start", "end" or "uniform". The exponent power defaults
      to 2. Example: graded_axis([0, 1, 3], [4, 6], bias=["end", "start"]).
    * Signed arctangent: give monotone stations and intervals per span.
      Positive strengths refine towards the second station, negative towards
      the first, zero (the default) is uniform. Example:
      graded_axis([0, 1, 3], intervals=[4, 6], arctan=[2, -3]).

    Both examples refine towards x=1. Counts refer to geometry intervals.
    In the second rule, uniform="incremental" uses repeated addition instead
    of linspace. Accumulated roundoff is retained even at a shared station.
    """
    import numpy as np

    if (divisions is None) == (intervals is None):
        raise ValueError("Choose either divisions with bias, or intervals with optional arctan.")
    use_power = divisions is not None
    if use_power:
        if bias is None or arctan is not None or uniform != "direct":
            raise ValueError("Use bias with divisions; arctan and incremental spacing require intervals.")
        power = 2.0 if power is None else power
        if (not isinstance(power, Real) or isinstance(power, bool)
                or not isfinite(power) or power <= 1):
            raise ValueError("Grading power must be finite and greater than one.")
    elif bias is not None or power is not None:
        raise ValueError("Bias and power require divisions, not intervals.")
    if uniform not in ("direct", "incremental"):
        raise ValueError("Uniform spacing must be 'direct' or 'incremental'.")

    try:
        stops = tuple(stations)
        counts = tuple(divisions if use_power else intervals)
        grading = bias if use_power else arctan
        rules = (0,) * len(counts) if grading is None else tuple(grading)
    except TypeError as exc:
        raise ValueError("Supply stations, counts and per-span grading as sequences.") from exc
    if (not counts or len(stops) != len(counts) + 1 or len(rules) != len(counts)
            or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in counts)):
        raise ValueError("Supply a positive integer count and grading per station pair.")
    if use_power and any(not isinstance(v, str) or v not in ("start", "end", "uniform")
                         for v in rules):
        raise ValueError("Choose start, end or uniform for each bias.")
    numbers = stops if use_power else stops + rules
    if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in numbers):
        raise ValueError("Stations and grading must be finite real numbers.")
    stops = np.asarray(stops, dtype=float)
    with np.errstate(over="ignore"):
        spans = np.diff(stops)
    if not np.isfinite(spans).all() or not (np.all(spans > 0) or not use_power and np.all(spans < 0)):
        raise ValueError("Use finite monotone stations, increasing for power grading.")

    parts = [stops[:1]]
    for a, b, span, count, rule in zip(stops[:-1], stops[1:], spans, counts, rules, strict=True):
        n = int(count)
        if use_power:
            if rule == "end":
                # Keep small distances to the graded endpoint accurate.
                t = np.linspace(1., 0., n + 1)[1:]**power
                segment = b * (1. - t) if a == 0. else b - span * t
            elif rule == "start":
                segment = a + span * np.linspace(0., 1., n + 1)[1:]**power
            else:
                segment = np.linspace(a, b, n + 1)[1:]
        elif rule:
            strength = float(rule)
            offset = span * np.arange(1, n + 1) / n
            if strength < 0:
                offset = span - offset
            angle = np.arctan(abs(strength) * offset / span)
            limit = np.arctan(abs(strength))
            if strength < 0:
                segment = a + span * (1 - angle / limit)
            else:
                segment = a + span * angle / limit
        elif uniform == "incremental":
            # Do not snap this endpoint to b: it belongs to the incoming span.
            parts.append(np.cumsum(np.r_[a, np.full(n, span / n)])[1:])
            continue
        else:
            segment = np.linspace(a, b, n + 1)[1:]
        segment[-1] = b
        parts.append(segment)
    axis = np.concatenate(parts)
    if not np.isfinite(axis).all() or not np.all(np.diff(axis) * np.sign(spans[0]) > 0):
        raise ValueError("Grading collapsed a span; check scale, grading and division counts.")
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
