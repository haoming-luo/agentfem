"""Full public fixed-plane J2 solve compared against COMM_SELF."""
from __future__ import annotations

import json
import traceback
import tempfile
from pathlib import Path
from dataclasses import asdict
import xml.etree.ElementTree as ET

import h5py

import numpy as np
from dolfinx import mesh as dm
from mpi4py import MPI

from agentfem import boundary_models as bm
from agentfem import constitutive, fields, mesh, models, solvers, steps, studies
from agentfem._trial_failures import RecoverableTrialError


def build(comm, *, prescribed=False, tilted=False, elastic_reference=False):
    domain = dm.create_unit_cube(comm, 2, 2, 2)
    model = models.create(study=studies.static_solid(dimension=3, nonlinear=True), mesh=domain)
    u = model.field(fields.displacement(domain))
    left = mesh.boundary(domain, lambda x: np.isclose(x[0], 0), name="left")
    right = mesh.boundary(domain, lambda x: np.isclose(x[0], 1), name="right")
    model.clamp(u, on=left)
    if elastic_reference:
        exterior = mesh.boundary(domain, lambda x: np.ones(x.shape[1], dtype=bool), name="exterior")
        model.fix(u, on=exterior, component=1, value=0.)
        model.fix(u, on=exterior, component=2, value=0.)
    material = model.material(constitutive.finite_strain_j2_logarithmic(
        young=1000., poisson=0., yield_stress=1000. if elastic_reference else 2., hardening_modulus=100.,
    ))
    angle = .03 if tilted else 0.
    model.add_boundary_model(bm.rigid_contact_pair(
        right, bm.rigid_body(bm.rigid_plane(
            point=(1.005, 0, 0), normal=(-np.cos(angle), np.sin(angle), 0),
        )),
        penalty=500.,
    ))
    model.traction((10., 0., 0.), on=right)
    if prescribed:
        model.fix(u, on=right, component=0, value=.015)
    step = model.step(
        target=u, material=material, incrementation=steps.fixed(4), progress=False,
        solver_options=solvers.newton(
            relative_tolerance=1e-9, absolute_tolerance=1e-10,
            maximum_iterations=30, line_search="backtracking",
            linear_solver=solvers.LinearSolverOptions(
                ksp_type="gmres", pc_type="jacobi", rtol=1e-12, max_it=1000,
            ),
        ),
    )
    return u, step


def sample(u, step):
    comm = u.function_space.mesh.comm
    n = u.function_space.dofmap.index_map.size_local
    local = np.column_stack((u.function_space.tabulate_dof_coordinates()[:n],
                             u.x.array.reshape(-1, 3)[:n]))
    values = np.concatenate(comm.allgather(local))
    coordinates = np.round(values[:, :3], 12)
    order = np.lexsort((coordinates[:, 2], coordinates[:, 1], coordinates[:, 0]))
    return values[order]


def material_sample(step):
    coordinates = step.response.state.reference_field.owned_physical_points.reshape(-1, 3)
    state = step.response.state.committed_state_vectors()[:len(coordinates)]
    values = np.concatenate(step.solution.function_space.mesh.comm.allgather(
        np.column_stack((coordinates, state)),
    ))
    xyz = np.round(values[:, :3], 12)
    return values[np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))]


def main():
    comm = MPI.COMM_WORLD
    # Independent scalar equilibrium of the elastic Hencky branch at nu=0:
    # P=E log(F)/F, F=1+d; P+k max(d-gap,0)=nominal traction.
    lo, hi = 0., .02
    for _ in range(80):
        mid = .5 * (lo + hi)
        residual = 1000. * np.log1p(mid)/(1.+mid) + 500.*max(mid-.005, 0.)-10.
        if residual > 0.:
            hi = mid
        else:
            lo = mid
    exact = .5*(lo+hi)
    _, elastic = build(comm, elastic_reference=True)
    elastic_u = elastic.solve()
    elastic_values = sample(elastic_u, elastic)
    np.testing.assert_allclose(elastic_values[:, 3], exact*elastic_values[:, 0],
                               rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(elastic_values[:, 4:], 0., atol=1e-10)
    np.testing.assert_allclose(elastic.energy_history[-1].contact_potential,
                               .5*500.*(exact-.005)**2, rtol=1e-8, atol=1e-10)
    reference_u, reference = build(MPI.COMM_SELF)
    reference_u = reference.solve()
    expected = sample(reference_u, reference)
    u, step = build(comm)
    u = step.solve()
    actual = sample(u, step)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(material_sample(step), material_sample(reference),
                               rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(sample(step.reaction_field(), step),
                               sample(reference.reaction_field(), reference),
                               rtol=1e-8, atol=1e-10)
    assert step.accepted_load_factor == 1.
    for serial_frame, parallel_frame in zip(reference.energy_history, step.energy_history, strict=True):
        for key, value in asdict(serial_frame).items():
            candidate = asdict(parallel_frame)[key]
            if isinstance(value, (int, float)):
                np.testing.assert_allclose(candidate, value, rtol=1e-8, atol=1e-10,
                                           err_msg=key)
    contact = step.contact_provider.evaluate()
    force = comm.allreduce(contact.contact_force_on_structure, op=MPI.SUM)
    reaction = sample(step.reaction_field(), step)[:, 3:].sum(axis=0)
    np.testing.assert_allclose(reaction + force + (10., 0., 0.), 0., atol=1e-8)
    assert step.energy_history[-1].contact_potential > 0.
    # Inject a local trial-domain failure on exactly one rank; all peers must
    # backtrack together rather than hang or commit a different increment.
    _, retry = build(comm)
    retry.solve(until=0.5)
    provider = retry.contact_provider
    original = provider._evaluate_local
    failures = [0]

    def reject_once():
        if (comm.rank == comm.size - 1 and failures[0] == 0
                and np.max(np.abs(retry.solution.x.array-retry.accepted_solution.x.array)) > 1e-8):
            failures[0] += 1
            raise RecoverableTrialError("injected local trial", code="TEST-TRIAL",
                                        provider="plane", status="trial_domain")
        return original()

    provider._evaluate_local = reject_once
    retried_u = retry.solve()
    assert comm.allreduce(failures[0], op=MPI.SUM) == 1
    np.testing.assert_allclose(sample(retried_u, retry), actual, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(material_sample(retry), material_sample(step),
                               rtol=1e-8, atol=1e-10)
    # Restart from an accepted, plastic, contacting state in the same partition.
    _, partial = build(comm)
    partial.solve(until=0.5)
    directory = comm.bcast(tempfile.mkdtemp(prefix="agentfem-plane-mpi-") if comm.rank == 0 else None)
    saved = partial.save_checkpoint(Path(directory) / "accepted")
    _, resumed = build(comm)
    resumed.load_checkpoint(saved)
    result = resumed.solve_result(output=Path(directory) / "results.xdmf", strict_output=True)
    resumed_u = resumed.solution
    np.testing.assert_allclose(sample(resumed_u, resumed), actual, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(material_sample(resumed), material_sample(step),
                               rtol=1e-8, atol=1e-10)
    assert result.status == "completed"
    dual = result.metadata["constraint_duals"][0]
    np.testing.assert_allclose(dual["force"], force, rtol=1e-8, atol=1e-10)
    energy_name = f"{resumed.contact_provider.name}_contact_energy"
    np.testing.assert_allclose(result.quantities[energy_name].value,
                               resumed.energy_history[-1].contact_potential,
                               rtol=1e-8, atol=1e-10)
    comm.barrier()
    if comm.rank == 0:
        tree = ET.parse(Path(directory) / "results.xdmf")
        items = [item for item in tree.iter("DataItem") if item.get("Format") == "HDF"]
        assert items
        for item in items:
            filename, dataset = item.text.strip().split(":", 1)
            with h5py.File(Path(directory) / filename, "r") as archive:
                values = archive[dataset][...]
                assert values.shape == tuple(int(x) for x in item.get("Dimensions").split())
                assert np.isfinite(values).all()
    # A mismatched identity must be rejected before mutating live state.
    if comm.size > 1:
        bad = Path(directory) / "wrong-partition.checkpoint.json"
        if comm.rank == 0:
            payload = json.loads(Path(saved).read_text())
            payload["identity"]["contact"]["trace"]["partitions"][0]["point_identity_sha256"] = "wrong"
            bad.write_text(json.dumps(payload))
        comm.barrier()
        before = resumed.solution.x.array.copy()
        rejected = False
        try:
            resumed.load_checkpoint(bad)
        except ValueError:
            rejected = True
        assert all(comm.allgather(rejected))
        np.testing.assert_array_equal(resumed.solution.x.array, before)
    # Contact and prescribed rows overlap: verify lifting and reaction, not
    # just free-row displacement under a natural load.
    _, serial_bc = build(MPI.COMM_SELF, prescribed=True)
    serial_bc_u = serial_bc.solve()
    _, parallel_bc = build(comm, prescribed=True)
    parallel_bc_u = parallel_bc.solve()
    np.testing.assert_allclose(sample(parallel_bc_u, parallel_bc), sample(serial_bc_u, serial_bc),
                               rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(sample(parallel_bc.reaction_field(), parallel_bc),
                               sample(serial_bc.reaction_field(), serial_bc),
                               rtol=1e-8, atol=1e-10)
    _, serial_tilt = build(MPI.COMM_SELF, tilted=True)
    serial_tilt_u = serial_tilt.solve()
    _, parallel_tilt = build(comm, tilted=True)
    parallel_tilt_u = parallel_tilt.solve()
    np.testing.assert_allclose(sample(parallel_tilt_u, parallel_tilt),
                               sample(serial_tilt_u, serial_tilt), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(material_sample(parallel_tilt), material_sample(serial_tilt),
                               rtol=1e-8, atol=1e-10)
    failure_evidence = {}
    for kind in ("permanent", "exhausted"):
        _, failed = build(comm)
        failed.solve(until=.5)
        accepted_u = failed.solution.x.array.copy()
        accepted_state = failed.response.state.committed_state_vectors().copy()
        evaluate = failed.contact_provider._evaluate_local
        attempts = [0]

        def reject_trial(failed=failed, accepted_u=accepted_u, attempts=attempts,
                         kind=kind, evaluate=evaluate):
            if (comm.rank == comm.size - 1
                    and np.max(np.abs(failed.solution.x.array-accepted_u)) > 1e-14):
                attempts[0] += 1
                if kind == "permanent":
                    raise ValueError("injected unsupported contact")
                raise RecoverableTrialError("injected persistent trial domain", code="TEST-TRIAL",
                                            provider="plane", status="trial_domain")
            return evaluate()

        failed.contact_provider._evaluate_local = reject_trial
        rejected = False
        try:
            failed.solve()
        except (RuntimeError, ValueError):
            rejected = True
        assert all(comm.allgather(rejected))
        assert failed.accepted_load_factor == .5
        np.testing.assert_array_equal(failed.solution.x.array, accepted_u)
        np.testing.assert_array_equal(failed.response.state.committed_state_vectors(), accepted_state)
        count = comm.allreduce(attempts[0], op=MPI.SUM)
        assert count == 1 if kind == "permanent" else count > 1
        failure_evidence[kind] = count
        failed.contact_provider._evaluate_local = evaluate
        repaired = failed.solve()
        np.testing.assert_allclose(sample(repaired, failed), actual, rtol=1e-8, atol=1e-10)
    point_counts = comm.gather(step.contact_provider.adapter.trace.point_count)
    if comm.rank == 0:
        print(json.dumps({"ranks": comm.size, "passed": True,
                          "single_rank_recovery": True, "checkpoint_restart": True,
                          "xdmf_hdf_roundtrip": True,
                          "failed_trial_counts": failure_evidence,
                          "analytical_elastic_displacement": exact,
                          "contact_points_per_rank": point_counts,
                          "checkpoint_directory": directory,
                          "maximum_displacement_error": float(np.max(np.abs(actual-expected)))}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
