# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Installed explicit-solid controls. Use --output NEW_DIRECTORY or --read DIRECTORY.

The cubes and impact pair use SI units. Verification covers discrete force
and energy balances. Spatial convergence and speedup remain separate checks.
"""

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from agentfem import provenance


DT, STEPS, SPLIT = .005, 24, 13
THETA = 2. * np.arcsin(.5 * DT * 10.)
CORNERS = np.array(list(product((0., 1.), repeat=3)))
CASES = ("elastic_hex8", "j2_tet4", "impact_hex8")
ELASTIC, J2, IMPACT = CASES
TOUCH = 4
SPEED = .1
GAP = SPEED * DT * np.sin(TOUCH * THETA) / np.sin(THETA)
PENALTY = 300.
IMPACT_POINTS = np.vstack((CORNERS[:, ::-1],
                           CORNERS[:, ::-1] * [.5, .5, 1.] + [.25, .25, 1. + GAP]))


def _impact_step(kernel, limit=.02, *, law=None, dt=DT, steps=STEPS, sliding=False):
    """A moving Q1 face hits a wider, fixed support. The upper end is clamped."""
    from agentfem import boundary_models, constitutive, fields, interfaces, mesh, models
    from agentfem import state, studies, units

    xyz = IMPACT_POINTS
    domain = mesh.from_arrays(coordinates=xyz, cells=np.arange(16).reshape(2, 8),
                              cell_type="hexahedron")
    model = models.create(mesh=domain, units=units.si(),
                          study=studies.dynamic_solid(method="explicit", dimension=3))
    u = model.field(fields.displacement(domain, degree=1))
    model.material(law or constitutive.isotropic_elastic(young=100., poisson=0., density=2.))
    for tag, z in enumerate((0., 1., 2. + GAP), 1):
        model.fix(u, on=mesh.face(domain, axis="z", value=z, tag=tag))

    def trace(z, tag):
        face = mesh.face(domain, axis="z", value=z, tag=tag)
        return interfaces.reference_trace_from_boundary(u, face, geometry="bilinear")

    secondary, moving = trace(1. + GAP, 4)
    primary, fixed = trace(1., 5)
    model.add_boundary_model(boundary_models.deformable_contact_pair(
        secondary, primary, penalty=PENALTY, search_radius=.1,
        **(dict(friction=.25, slip_speed=.05) if sliding else {}),
        secondary_dofs=moving, primary_dofs=fixed, candidate_nodes=np.ones(4, bool)))
    initial = state.second_order_state(u)
    initial.v.x.array.reshape(-1, 3)[moving, 2] = -SPEED
    if sliding:
        initial.v.x.array.reshape(-1, 3)[moving, 0] = .02
    return model.step(target=u, dt=dt, steps=steps, state=initial, progress=False,
                      execution_kernel=kernel, save_every=8, contact_motion_limit=limit)


def _impact_depth(i):
    """Two exact modal solutions joined at first touch, positive downwards.

    Moving area A=1/4 m², lumped mass rho*A/2=1/4 kg. The gap enforces
    first touch at step four. During contact the foundation adds PENALTY*A
    to the axial stiffness 100*A. No time-marching reference solver.
    """
    if i <= TOUCH:
        return SPEED * DT * np.sin(i * THETA) / np.sin(THETA)
    phase = 2. * np.arcsin(.5 * DT * np.sqrt(100. + PENALTY))
    offset = GAP * PENALTY / (100. + PENALTY)
    angle = (i - TOUCH) * phase
    return (offset + (GAP - offset) * np.cos(angle)
            + SPEED * np.cos(TOUCH * THETA) * DT * np.sin(angle) / np.sin(phase))


def _plastic():
    from agentfem import constitutive
    return constitutive.J2LinearIsotropicHardening(100., .25, .2, 3.)


def _step(case, kernel):
    if case == IMPACT:
        return _impact_step(kernel)
    from agentfem import amplitudes, constitutive, fields, mesh, models, studies, units

    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1),
                          cell_type="hexahedron" if case == ELASTIC else "tetrahedron")
    model = models.create(mesh=domain, units=units.si(),
                          study=studies.dynamic_solid(method="explicit", dimension=3))
    u = model.field(fields.displacement(domain, degree=1))
    model.fix(u, on=mesh.face(domain, axis="x", value=0., tag=1))
    if case == ELASTIC:
        model.material(constitutive.isotropic_elastic(young=100., poisson=0., density=2.))
        model.nodal_force((.25, 0., 0.), at=CORNERS[4:])
    else:
        model.material(constitutive.explicit_small_strain_j2(_plastic(), density=2.))
        right = mesh.face(domain, axis="x", value=1., tag=2)
        model.fix(u, on=right, components=(1, 2))
        model.prescribe(u, amplitudes.quintic_step(0., .02, end_time=.1), on=right, component=0)
    options = {} if kernel is None else {"execution_kernel": kernel}
    return model.step(target=u, dt=DT, steps=STEPS, progress=False, history_every=8,
                      save_every=8, **options)


def _extension(case, index):
    if case == ELASTIC:
        return .01 * (1. - np.cos(index * THETA))
    s = min(index * DT / .1, 1.)
    return .02 * (10*s**3 - 15*s**4 + 6*s**5)


def _reference(case):
    if case == ELASTIC:
        # With nu=0 the four free vertices share one axial mode. Its lumped
        # mass is rho/2 = 1 kg, stiffness 100 N/m and total applied force 1 N.
        phase = STEPS * THETA
        u = _extension(case, STEPS)
        v = .01 * np.sin(phase) * np.sin(THETA) / DT
        return (u, v, np.cos(phase)), np.diag([100. * u, 0., 0.]), None
    # Full transverse restraint gives a uniform uniaxial *strain* path.
    law, history = _plastic(), None
    for index in range(1, STEPS + 1):
        u = _extension(case, index)
        point = law.update(np.diag([u, 0., 0.]), history)
        history = point.state
    return (u, 0., 0.), point.stress, history.equivalent_plastic_strain


def _kinematic_errors(step, motion):
    from agentfem import results

    errors = {}
    for name, unit, value in zip(("u", "v", "a"), ("m", "m_s", "m_s2"), motion, strict=True):
        actual = results.sample_points(getattr(step.state, name), CORNERS)
        errors[f"{name}_{unit}"] = _compare(actual, CORNERS * [value, 0., 0.])
    return errors


def _compare(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2.e-10, atol=2.e-12, equal_nan=False)
    return float(np.max(np.abs(actual - expected), initial=0.))


def _run(case, kernel, path):
    start = perf_counter()
    step = _step(case, kernel)
    result = step.solve_result(output=path)
    elapsed = (perf_counter() - start) * 1000.
    run = result.metadata["resident_execution"]
    if (run["requested"] != kernel.summary() or run["executed_device"] != kernel.device
            or run["completed"] != STEPS or bool(run["measurements"]["graph_windows"]) != kernel.capture):
        raise ValueError("Execution differs from the requested device, replay or increment count.")
    return step, result, elapsed


def _cube_measures(case, step, partial, result, checks, *, ordinary_reference):
    motion, stress, peeq = _reference(case)
    if case == ELASTIC and ordinary_reference:
        ordinary = _step(case, None)
        ordinary.run()
        checks["ordinary_vs_discrete"] = _kinematic_errors(ordinary, motion)
    checks["target_vs_discrete"] = _kinematic_errors(step, motion)
    values = result.field("S").reshape(8 if case == ELASTIC else 6, 3, 3)
    checks["stress_Pa"] = _compare(values, np.broadcast_to(stress, values.shape))
    fields = step.residual.latest
    right = fields["u"][:, 0] > motion[0] / 2.
    if right.sum() != 4:
        raise ValueError("Expected four moving vertices.")
    reactions = np.array([result.field("RF")[side, 0].sum() for side in (~right, right)])
    target = np.array([-stress[0, 0], 0. if case == ELASTIC else stress[0, 0]])
    checks["reaction_N"] = _compare(reactions, target)
    u = np.mean(fields["u"][right, 0])
    data = dict(left_support_N=reactions[0], right_support_N=reactions[1],
                axial_stress_Pa=values[0, 0, 0], extension_m=u)
    if case == ELASTIC:
        # One kilogram on the loaded end. The standard central-difference
        # invariant includes a correction to the physical kinetic energy.
        data.update(inertia_N=fields["a"][right, 0].mean(), applied_N=1.,
                    kinetic_J=.5 * np.mean(fields["v"][right, 0]**2),
                    stored_J=.5 * u * values[:, 0, 0].mean(), work_J=u)
    else:
        checks["peeq"] = _compare(result.field("STATE_PEEQ"), np.full(6, peeq))
        # At the interrupted station the imposed quintic has nonzero
        # acceleration. Its exact half-step difference includes a quartic term.
        split = partial.residual.latest
        s, h = SPLIT * DT / .1, DT / .2
        acceleration = 2. * (60*s*(1-s)*(1-2*s) + (60*s-30)*h*h)
        split_u = _extension(case, SPLIT)
        moving = split["u"][:, 0] > .5 * split_u
        accel = split["a"][moving, 0]
        checks["imposed_a_m_s2"] = _compare(accel, np.full(4, acceleration))
        # Proportional monotone loading gives the same point response in
        # one increment. The moving end also accelerates one kilogram.
        axial = _plastic().update(np.diag([split_u, 0., 0.])).stress[0, 0]
        forces = np.array([split["reaction"][side, 0].sum() for side in (~moving, moving)])
        checks["split_reaction_N"] = _compare(forces, np.array([-axial, axial + acceleration]))
        data.update(split_left_N=forces[0], split_right_N=forces[1], split_inertia_N=accel.mean())
        # Unit volume. Integrate the two straight portions of the monotone
        # axial stress-strain curve. Yield is at strain .0025, axial stress .3 Pa.
        p = result.field("STATE_PEEQ")
        elastic = np.diag([u, 0., 0.]) - result.field("STATE_PLASTIC")
        data.update(stored_J=.5 * np.mean((values * elastic).sum(axis=(1, 2))),
                    hardening_J=1.5 * np.mean(p*p), dissipated_J=.2 * p.mean(),
                    work_J=.5 * (.0025*.3 + (u-.0025)*(.3 + stress[0, 0])))
    return data


def _impact_measures(step, result, kernel, checks):
    from agentfem import mesh

    _, labels = mesh.nodal_selection(at=IMPACT_POINTS).bind(step.state.u)
    order = np.asarray(labels)
    moving = order[8:12]
    f = step.residual.latest
    depth = _impact_depth(STEPS)
    force = .25 * PENALTY * (depth - GAP)
    checks["face_motion_m"] = _compare(f["u"][moving, 2], np.full(4, -depth))
    checks["contact_N"] = _compare(f["contact_force"].sum(axis=0), np.array([0., 0., force]))
    checks["contact_J"] = _compare(f["contact_energy"].sum(), .5 * force * (depth - GAP))
    rf = result.field("RF")[order]
    moment = np.cross(IMPACT_POINTS - [.5, .5, 0.], rf).sum(axis=0)
    checks["moment_Nm"] = _compare(moment, np.zeros(3))
    checks["reaction_N"] = _compare(rf[:, 2].reshape(4, 4).sum(axis=1),
                                    np.array([0., force, 0., 25.*depth]))
    if not np.all(f["v"][moving, 2] > 0.):
        raise ValueError("Expected rebound during active contact.")

    # Deliberately outrun a tighter motion bound after contact, then retry
    # to a safe station. No unchecked trial fields may become observable.
    probe = _impact_step(kernel, limit=.005)
    onset_error = []
    for i in (TOUCH-1, TOUCH, TOUCH+1, 8):
        probe.run(until_step=i)
        onset_error.append(_compare(probe.residual.latest["gaps"], np.full(4, GAP - _impact_depth(i))))
    checks["onset_gap_m"] = max(onset_error)
    before = {k: v.copy() for k, v in probe.residual.latest.items()}
    try:
        probe.run(until_step=16)
    except ValueError as error:
        if "Rejected window" not in str(error) or probe.completed_steps != 8:
            raise
    else:
        raise ValueError("Expected rejection beyond the prescribed motion limit.")
    for name, value in before.items():
        np.testing.assert_array_equal(probe.residual.latest[name], value, err_msg=name)
    probe.run(until_step=9)
    checks["retry_gap_m"] = _compare(probe.residual.latest["gaps"], np.full(4, GAP-_impact_depth(9)))
    return dict(base_support_N=rf[:8, 2].sum(), top_support_N=rf[12:, 2].sum(),
                contact_N=f["contact_force"][:, 2].sum(), inertia_N=.25 * f["a"][moving, 2].mean(),
                kinetic_J=.125 * np.mean(f["v"][moving, 2]**2),
                stored_J=12.5 * np.mean(f["u"][moving, 2]**2),
                contact_energy_J=f["contact_energy"].sum(), initial_J=.125 * SPEED**2)


def _balances(case, q):
    """Independent force and work checks, also applied to the sealed quantities.

    In each linear mode the invariant is K + U - dt² m a²/8. At first
    touch both the force and the potential are continuous, so this also
    holds across the change of stiffness. Keep the correction separate.
    """
    if case == J2:
        return (q["split_left_N"] + q["split_right_N"] - q["split_inertia_N"],
                q["stored_J"] + q["hardening_J"] + q["dissipated_J"] - q["work_J"])
    if case == ELASTIC:
        return (q["left_support_N"] + q["applied_N"] - q["inertia_N"],
                q["kinetic_J"] + q["stored_J"] - q["work_J"]
                - DT**2/8 * (q["inertia_N"]**2 - q["applied_N"]**2))
    return (q["top_support_N"] + q["base_support_N"] - q["inertia_N"],
            q["kinetic_J"] + q["stored_J"] + q["contact_energy_J"] - q["initial_J"]
            - DT**2/8 * q["inertia_N"]**2 / .25)


def _compare_frames(current, baseline):
    """Match physical nodes across partitions and check each saved time."""
    fields = ("U", "UMAG", "Velocity", "Acceleration")
    differences = {key: 0. for key in fields}
    with h5py.File(current) as a, h5py.File(baseline) as b:
        for af, bf in zip(a["Frames"].values(), b["Frames"].values(), strict=True):
            _compare(af.attrs["coordinate"], bf.attrs["coordinate"])
            xyz = [frame["Geometry"][:] for frame in (af, bf)]
            if any(len(nodes) != len(np.unique(nodes, axis=0)) for nodes in xyz):
                raise ValueError("The reference controls require distinct spatial nodes.")
            i, j = (np.lexsort(nodes.T) for nodes in xyz)
            _compare(xyz[0][i], xyz[1][j])
            for key in fields:
                error = _compare(af["Point"][key][:][i], bf["Point"][key][:][j])
                differences[key] = max(differences[key], error)
    return differences


def _control(root, case, kernel, reference, baseline_dir):
    from agentfem import time, verification

    folder = root / case
    folder.mkdir()
    cpu, _, cpu_ms = _run(case, time.ResidentExecution(device="cpu", window=kernel.window), folder / "cpu.xdmf")
    step, result, target_ms = _run(case, kernel, folder / "fields.xdmf")
    latest = step.residual.latest
    checks = {"target_vs_cpu": {name: _compare(latest[name], value)
                                 for name, value in cpu.residual.latest.items() if value.size}}
    partial = _step(case, kernel)
    partial.run(until_step=SPLIT)
    if partial.completed_steps != SPLIT:
        raise ValueError("The interruption missed its requested time.")
    if case == J2 and not np.all(partial.residual.latest["peeq"] > 0.):
        raise ValueError("The requested interruption must occur after plastic onset.")
    checkpoint = partial.save_checkpoint(folder / "checkpoint")
    resumed = _step(case, kernel)
    resumed.load_checkpoint(checkpoint)
    if resumed.completed_steps != SPLIT:
        raise ValueError("Restart did not restore the interrupted step.")
    resumed.run()
    if resumed.completed_steps != STEPS:
        raise ValueError("Incomplete continuation.")
    for name, value in latest.items():
        np.testing.assert_array_equal(resumed.residual.latest[name], value, err_msg=name)

    physics = (_impact_measures(step, result, kernel, checks) if case == IMPACT else
               _cube_measures(case, step, partial, result, checks, ordinary_reference=reference is None))
    if reference is not None:
        baseline = reference["cases"][case]
        checks["verified_reference"] = {key: _compare(value, baseline["physics"][key])
                                        for key, value in physics.items()}
        checks["reference_seal"] = baseline["seal"]
        checks["reference_fields"] = _compare_frames(
            folder / "fields.h5", baseline_dir / case / "fields.h5")
    for key, value in physics.items():
        name, unit = key.rsplit("_", 1)
        result.add_quantity(name, value, unit=unit)
    force, energy = _balances(case, physics)
    checks.update(force_balance_N=abs(force), energy_balance_J=abs(energy))
    claims = [verification.VerificationClaim.compare(
        name=name, observable=name, actual=value, expected=0., absolute_tolerance=tol,
        reference=reference, validity_domain=case)
        for name, value, tol, reference in (
            ("force_balance_N", force, 2.e-10, "External resultant minus lumped inertia"),
            ("energy_balance_J", energy, 2.e-14,
             "Monotone bilinear work" if case == J2 else "Central-difference energy invariant"))]
    result.verify(claims=claims, required_artifacts=("fields_xdmf", "fields_hdf5")).require()
    receipt = dict(restart_exact=True, max_abs=checks, physics=physics,
                   measurements=result.metadata["resident_execution"]["measurements"],
                   cpu_ms=cpu_ms, target_ms=target_ms)
    if case == IMPACT:
        receipt["motion_limit_check"] = dict(first_touch_step=TOUCH, limit_m=.005,
                                               rejected_until=16, restored_at=8, retried_until=9)
    result.metadata["resident_control"] = receipt
    manifest = result.write_manifest(folder / "result.json", include_histories=True)
    seal = provenance.verify_manifest(manifest)
    if not seal.verified:
        raise ValueError(seal.format())
    return dict(seal=seal.seal_id, **receipt)


def readback(root):
    """Check the exact saved manifests and registered field files without solving."""
    root = Path(root).expanduser().resolve()
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    if (report["schema"] != "agentfem.resident-project.v1" or set(report["cases"]) != set(CASES)
            or (report["dt_s"], report["steps"], report["interrupted_after"]) != (DT, STEPS, SPLIT)):
        raise ValueError("Unexpected verification cases or time schedule.")
    for case in CASES:
        entry = report["cases"][case]
        saved = provenance.read_verified_manifest(root / case / "result.json",
                                                  expected_seal=entry["seal"])
        if saved["status"] != "completed" or saved["trust_level"] != "verified":
            raise ValueError(f"Incomplete result or missing reference check for {case}.")
        run = saved["metadata"]["resident_execution"]
        if run["requested"] != report["execution"] or run["measurements"] != entry["measurements"]:
            raise ValueError("Execution record differs from the sealed result.")
        history = {h["name"]: h for h in saved["history_records"]}
        indices = np.arange(1, STEPS + 1)
        _compare(history["accepted_increment"]["values"], indices)
        _compare(history["time_increment"]["abscissa"], DT * indices)
        _compare(history["time_increment"]["values"], np.full(STEPS, DT))
        if {k: v for k, v in entry.items() if k != "seal"} != saved["metadata"]["resident_control"]:
            raise ValueError("Control report differs from its sealed evidence.")
        values = {q["name"] + "_" + str(q["unit"]): q["value"] for q in saved["quantity_records"]}
        if any(values[key] != value for key, value in entry["physics"].items()):
            raise ValueError("Physical quantities disagree with the control report.")
        force, energy = _balances(case, values)
        if abs(force) > 2.e-10 or abs(energy) > 2.e-14:
            raise ValueError("Saved force or energy balance failed.")
        with h5py.File(root / case / saved["artifacts"]["fields_hdf5"], "r") as data:
            frames = data["Frames"]
            for frame, i in zip(frames.values(), range(0, STEPS + 1, 8), strict=True):
                _compare(frame.attrs["coordinate"], i * DT)
                xyz = frame["Geometry"][:]
                if case == IMPACT:
                    expected = np.zeros_like(xyz)
                    expected[np.isclose(xyz[:, 2], 1. + GAP), 2] = -_impact_depth(i)
                else:
                    expected = xyz * [_extension(case, i), 0., 0.]
                _compare(frame["Point/U"][:], expected)
    return report


def qualify(root, *, device="cpu", capture=False, reference=None):
    """Run locally or reuse an independently verified, conventional FE control.

    No-JIT environments must not silently skip the ordinary FE comparison.
    Transport the complete sealed reference and compare every observable.
    """
    from agentfem import time

    baseline_dir = None if reference is None else Path(reference).expanduser().resolve()
    if baseline_dir is not None:
        reference = readback(baseline_dir)
        if "ordinary_vs_discrete" not in reference["cases"][ELASTIC]["max_abs"]:
            raise ValueError("A direct, ordinary FE reference is required.")
    kernel = time.ResidentExecution(device=device, window=8, capture=capture)
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = dict(schema="agentfem.resident-project.v1", execution=kernel.summary(),
                  dt_s=DT, steps=STEPS, interrupted_after=SPLIT,
                  timing="One CPU then target run, model creation through field output in ms",
                  cases={case: _control(root, case, kernel, reference, baseline_dir) for case in CASES})
    (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
    return readback(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--read", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--reference", type=Path, help="Sealed FE reference for no-JIT hosts.")
    args = parser.parse_args()
    data = readback(args.read) if args.read else qualify(
        args.output, device=args.device, capture=args.capture, reference=args.reference)
    print(json.dumps(data, allow_nan=False))
