# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Research control for rank-local element actions and an owner-side PCG solve."""

import argparse
import json

from mpi4py import MPI
import numpy as np

from agentfem.mechanics._matrix_free import Elasticity

if __package__:
    from .verify_matrix_free import _error, _host, problem
else:
    from verify_matrix_free import _error, _host, problem


class _RankFailure(RuntimeError):
    """All processes have agreed to skip the next reduction."""


def _checked(comm, local_work):
    """Agree on local preparation errors before entering a data collective."""
    error = None
    try:
        result = local_work()
    except Exception as exc:
        error = f"rank {comm.rank} {type(exc).__name__}: {exc}"
    failures = [message for message in comm.allgather(error) if message]
    if failures:
        raise _RankFailure(" | ".join(failures))
    return result


def _prepare(comm, local_rank, args):
    xyz, cells, material, fixed, load, scale, lift = problem(args.element, args.n, args.loads)
    if not 2 <= comm.size <= len(cells):
        raise ValueError("Use at least two processes and one cell per rank.")
    if args.fail_rank is not None and not 0 <= args.fail_rank < comm.size:
        raise ValueError("The failure probe must name a participating rank.")
    device = args.device
    if device == "cuda":
        if not args.host_staging:
            raise ValueError("CUDA requires explicit --host-staging for MPI transfers.")
        device = f"cuda:{local_rank}"
    ids = np.array_split(np.arange(len(cells)), comm.size)[comm.rank]
    nodes, inverse = np.unique(cells[ids], return_inverse=True)
    local = Elasticity(xyz[nodes], inverse.reshape(len(ids), -1), material, fixed[nodes], device=device)
    weights = local._weights(local.upload(scale[ids]))
    count = 0

    def contribution(u):
        nonlocal count
        count += 1
        if count == 4 and comm.rank == args.fail_rank:
            raise RuntimeError("injected local action failure")
        batch = None if u is None else local.upload(u[:, nodes])
        values = _host(local._apply(batch, weights))
        if not np.isfinite(values).all():
            raise FloatingPointError("Invalid local action.")
        buffer = np.zeros((len(values), *xyz.shape))
        buffer[:, nodes] = values
        return buffer

    details = dict(rank=comm.rank, device=device, cells=len(ids), nodes=len(nodes))
    data = (xyz, cells, material, fixed, load, scale, lift)
    return contribution, details, data


def _control(data, distributed, ranks):
    xyz, cells, material, fixed, load, scale, lift = data
    reference = Elasticity(xyz, cells, material, fixed)
    probe = np.random.default_rng(34).normal(size=load.shape)
    errors = dict(action=_error(distributed(probe), reference.matvec(probe, scale)),
                  diagonal=_error(distributed(None)[0], reference.diagonal(scale)))
    ordinary = reference.solve(load, scale, lift)
    # Only the owner chooses the next operation and tests convergence.
    # Every diagonal, search direction and final residual uses rank-local cells.
    split = reference._pcg(load, lift, distributed, 1.e-10, 0., 1000)
    internal = distributed(split.displacement)
    errors.update(displacement=_error(split.displacement, ordinary.displacement),
                  reaction=_error(split.reaction, ordinary.reaction),
                  energy=_error(.5*(split.displacement*internal).sum(axis=(1, 2)),
                                reference.energy(ordinary.displacement, scale)))
    return dict(status="passed", scope="research_matrix_free_mpi", ranks=ranks,
                cells=len(cells), nodes=len(xyz), loads=len(load),
                extra_interface_nodes=sum(r["nodes"] for r in ranks)-len(xyz),
                iterations=split.iterations.tolist(), residual_norm=split.residual_norm.tolist(),
                max_abs=errors)


def _failure(error):
    return dict(status="failed", error=type(error).__name__, detail=str(error))


def qualify(comm, args):
    shared = comm.Split_type(MPI.COMM_TYPE_SHARED, key=comm.rank)
    local_rank = shared.rank
    shared.Free()
    try:
        contribution, details, data = _checked(comm, lambda: _prepare(comm, local_rank, args))
    except _RankFailure as exc:
        return _failure(exc)
    ranks = comm.gather(details, root=0)

    def reduce(u):
        buffer = _checked(comm, lambda: contribution(u))
        if comm.rank == 0:
            comm.Reduce(MPI.IN_PLACE, buffer, op=MPI.SUM, root=0)
        else:
            comm.Reduce(buffer, None, op=MPI.SUM, root=0)
        return buffer

    if comm.rank:
        while True:
            command, value = comm.bcast(None, root=0)
            if command == "stop":
                return value
            try:
                reduce(value)
            except _RankFailure:
                # The owner observed this same exception and will broadcast stop.
                continue

    def distributed(u):
        comm.bcast(("apply", u), root=0)
        return reduce(u)

    try:
        report = _control(data, distributed, ranks)
        report.update(element=args.element, host_staging=args.device == "cuda")
    except Exception as exc:
        report = _failure(exc)
    # Also release waiting peers on owner-only failures, e.g. a failed comparison.
    comm.bcast(("stop", report), root=0)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "torch-cpu", "cuda"), default="cpu")
    parser.add_argument("--host-staging", action="store_true")
    parser.add_argument("--element", choices=("tet4", "hex8"), default="tet4")
    parser.add_argument("--n", type=int, default=2)
    parser.add_argument("--loads", type=int, default=3)
    parser.add_argument("--fail-rank", type=int, help="Inject a local exception before reduction.")
    comm = MPI.COMM_WORLD
    report = qualify(comm, parser.parse_args())
    if comm.rank == 0:
        print(json.dumps(report, allow_nan=False), flush=True)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
