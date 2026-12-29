# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise rejection in a trusted fixture, separately from its normal CLI run."""
from dataclasses import replace
import json
from pathlib import Path
import runpy

import numpy as np

from solid_verification import difference, ordering

PROJECTS = {f"j2-{cell}-{control}": (cell, control)
            for cell in ("tetrahedron", "hexahedron") for control in ("extension", "traction")}


def source(name):
    if name == "reaction":
        return Path(__file__).with_name("reaction.py").read_text(encoding="utf-8")
    cell, control = PROJECTS[name]
    template = Path(__file__).with_name("j2.py").read_text(encoding="utf-8")
    return (template.replace('CELL = "hexahedron"', f'CELL = "{cell}"')
            .replace('CONTROL = "extension"', f'CONTROL = "{control}"'))


def snapshot(step):
    state = step.state
    values = [step.solution.x.array, step.load_factor.value, state.stress.values, state.tangent.values,
              *state.snapshot().values(), *(f.values for f in state.transaction.trial.values()),
              *(c.value for c, _, _ in step.prescribed_values)]
    return [np.array(v, copy=True) for v in values], (
        step.accepted_load_factor, tuple(step.accepted_increments), tuple(step.energy_history))


def reject(step, control):
    from agentfem import steps

    before, ledger = snapshot(step)
    policy, increments = step.solver_options, step.incrementation
    # One correction cannot equilibrate the plastic traction increment.
    # With prescribed extension reject an equilibrated trial at the material limit.
    step.solver_options = replace(policy, error_if_not_converged=False)
    if control == "traction":
        step.solver_options = replace(step.solver_options, maximum_iterations=1)
    else:
        step.incrementation = steps.automatic(
            initial=.125, minimum=.125, maximum=.125, maximum_inelastic_increment=.0002)
    try:
        step.solve(until=.75)
        last = step.attempted_increments[-1]
        assert not last.converged and last.load_factor == .75 and last.plastic_points > 0
        reason = "maximum nonlinear iterations" if control == "traction" else "maximum equivalent plastic"
        assert reason in last.rejection_reason, last
        after, restored = snapshot(step)
        assert restored == ledger
        for x, y in zip(before, after, strict=True):
            np.testing.assert_array_equal(x, y)
        return last.rejection_reason
    finally:
        step.solver_options, step.incrementation = policy, increments


def history(factory, control, *, fail):
    step = factory()
    frames = []
    for i in range(1, 9):
        if fail and i == 6:
            reason = reject(step, control)
        step.solve(until=i / 8)
        point = step.state
        frame = {
            "U": step.solution.x.array.copy().reshape(-1, 3),
            "RF": step.reaction_field().x.array.copy().reshape(-1, 3),
            "S": point.stress.values.copy(), "PE": point.plastic_strain.values.copy(),
            "PEEQ": point.equivalent_plastic_strain.values.copy().reshape(-1),
            "energy": np.array([step.energy_history[-1].elastic_strain_energy,
                                step.energy_history[-1].isotropic_hardening_energy,
                                step.energy_history[-1].plastic_dissipation,
                                step.energy_history[-1].internal_energy]),
        }
        frames.append(frame)
    data = {key: np.stack([f[key] for f in frames]) for key in frames[0]}
    data["nodes"] = step.solution.function_space.tabulate_dof_coordinates().copy()
    data["points"] = step.state.stress.owned_physical_points.reshape(-1, 3)
    assert len(step.accepted_increments) == 8 and len(step.attempted_increments) == 8 + int(fail)
    return data, reason if fail else None


def challenge(project):
    # Run only on the host that just generated this local fixture, never on a downloaded result.
    if (project / "case.py").read_bytes() != source(project.name).encode():
        raise ValueError("Expected an unmodified local validation fixture.")
    factory = runpy.run_path(str(project / "case.py"))["specimen"]
    if project.name == "reaction":
        problem = factory()
        u = problem.solution.x.array
        initial, options = u.copy(), problem.solver_options
        problem.solver_options = replace(options, maximum_iterations=1, error_if_not_converged=False)
        try:
            problem.solve_result()
        except RuntimeError as exc:
            assert "AFM-NEWTON-FAILED" in str(exc)
        else:
            raise AssertionError("A failed Newton attempt produced a result.")
        assert not problem.last_solve_info.converged and problem.last_solve_info.iterations == 1
        np.testing.assert_array_equal(u, initial)
        problem.solver_options = options
        problem.solve()
        assert problem.last_solve_info.converged
        np.testing.assert_array_equal(u, factory().solve().x.array)
        return "Nonlinear rollback and retry passed"
    _, control = PROJECTS[project.name]
    clean, _ = history(factory, control, fail=False)
    retried, reason = history(factory, control, fail=True)
    for key, ref in clean.items():
        np.testing.assert_array_equal(retried[key], ref, err_msg=key)
    validate(clean)
    np.savez(project.parent / (project.name + ".npz"), **clean, rejection=reason)
    return reason

def validate(data, *, refinement=1):
    # Independent uniaxial return: epsilon = sigma/E + p; transverse plastic strain = -p/2.
    sigma = np.array([100., 200., 210., 0., 210., 220., 110., 0.]) * 1.e6
    p = np.array([0., 0., 1., 1., 1., 2., 2., 2.]) * .001
    xyz, ip = data["nodes"], data["points"]
    assert xyz.shape == ((3*refinement + 1)*(2*refinement + 1)**2, 3)
    assert ip.shape in ((96*refinement**3, 3), (288*refinement**3, 3))
    left = np.isclose(xyz[:, 0], 0.)
    for i, (s, e) in enumerate(zip(sigma, p, strict=True)):
        lateral = -.3*s/200.e9 - e/2
        difference("U", data["U"][i], xyz * [s/200.e9 + e, lateral, lateral])
        stress = np.diag([s, 0., 0.])
        plastic = np.diag([e, -e/2, -e/2])
        difference("S", data["S"][i], np.broadcast_to(stress, (len(ip), 3, 3)))
        difference("E", data["PE"][i], np.broadcast_to(plastic, (len(ip), 3, 3)))
        difference("E", data["PEEQ"][i], np.full(len(ip), e))
        difference("force", data["RF"][i, left].sum(axis=0)[None, :], [[-.02*s, 0., 0.]])
        parts = np.array([s*s/(2*200.e9), .5*10.e9*e*e, 200.e6*e]) * .02
        difference("energy", data["energy"][i][None, :], np.append(parts, parts.sum())[None, :])
    assert np.all(np.diff(data["PEEQ"], axis=0) >= -1e-14)


def load(root, name):
    with np.load(root / (name + ".npz"), allow_pickle=False) as saved:
        data = dict(saved)
    validate(data)
    reason = str(data.pop("rejection"))
    for which, keys in (("nodes", ("U", "RF")), ("points", ("S", "PE", "PEEQ"))):
        xyz = data[which]
        order = ordering([tuple(p) for p in xyz.round(12)])
        data[which] = xyz[order]
        for key in keys:
            data[key] = data[key][:, order]
    return data, reason


def saved_fields(project):
    import h5py
    path, = project.glob("outputs/*/*.xdmf")
    with h5py.File(path.with_suffix(".h5"), "r") as f:
        frame = f["Frames/0000"]
        xyz = frame["Geometry"][:]
        order = ordering([tuple(p) for p in xyz.round(12)])
        return (xyz[order], {k: v[:][order] for k, v in frame["Point"].items()},
                {k: v[:] for k, v in frame.get("Cell", {}).items()})


def check(project, mode):
    path, = project.glob("outputs/*/result.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    metadata = record["metadata"]
    solve = metadata["solve"]
    assert solve["converged"]
    name = project.name
    xyz, nodes, cells = saved_fields(project)
    if name == "reaction":
        assert xyz.shape == (42, 3) and solve["function_norm"] < 1.e-10
        if mode != "petsc":
            assert solve["kind"] == "serial_newton" and solve["forms"] == "precompiled"
        error = float(np.max(np.abs(nodes["Temperature"] - (1 + xyz[:, 0]))))
        assert error < 1.e-10
        return {"project": name, "max_error": error, "iterations": solve["iterations"]}

    cell, control = PROJECTS[name]
    data, reason = load(project.parent, name)
    expected = "maximum nonlinear iterations" if control == "traction" else "maximum equivalent plastic"
    assert expected in reason
    assert len(data["points"]) == (96 if cell == "hexahedron" else 288)
    assert solve["completed_step"] and solve["accepted_increment_count"] == solve["attempt_count"] == 8
    step = metadata["step"]
    assert step["units"]["name"] == "SI" and step["accepted_load_factor"] == 1.
    assert step["equilibrium"]["algebra"] == ("petsc_ksp" if mode == "petsc" else "scipy.sparse.linalg.splu")
    np.testing.assert_allclose(xyz, data["nodes"], rtol=0, atol=1.e-12)
    for field, kind in [("U", "U"), ("RF", "force")]:
        difference(kind, nodes[field], data[field][-1])
    n = 12 if cell == "hexahedron" else 72
    for field, kind in (("S_CELL", "S"), ("MISES_CELL", "S"), ("PE_CELL", "E"), ("PEEQ_CELL", "E")):
        value = cells[field]
        assert value.shape[0] == n
        target = {"PE_CELL": np.diag([.002, -.001, -.001]).ravel(), "PEEQ_CELL": .002}.get(field, 0.)
        difference(kind, value, np.broadcast_to(target, value.shape))
    history = {item["name"]: item for item in record["history_records"]}
    for i, key in enumerate(("elastic_strain_energy", "isotropic_hardening_energy",
                             "plastic_dissipation", "internal_energy")):
        series = history[key]
        assert series["unit"] == step["units"]["derived"]["energy"]
        np.testing.assert_array_equal(series["abscissa"], np.arange(1, 9) / 8)
        difference("energy", np.array(series["values"])[None, :], data["energy"][:, i][None, :])
    expected_load = ([.5, 1, 2.05, 1, 2.05, 3.1, 2.55, 2.] if control == "extension" else
                     [100., 200., 210., 0., 210., 220., 110., 0.])
    np.testing.assert_allclose(history["load_amplitude"]["values"], np.array(expected_load) / max(expected_load),
                               rtol=0, atol=1.e-14)
    if control == "extension":
        assert np.max(np.abs(history["energy_balance_error"]["values"])) < 1.e-8
    return {"project": name, "increments": 8, "points": len(data["points"]), "rollback": reason}


def compare(reference, candidate):
    import hashlib
    for name in (*PROJECTS, "reaction"):
        def digest(root, name=name):
            return hashlib.sha256((root / name / "case.py").read_bytes()).hexdigest()

        assert digest(reference) == digest(candidate) == hashlib.sha256(source(name).encode()).hexdigest()
        errors = {}
        if name == "reaction":
            x, r, _ = saved_fields(reference / name)
            y, a, _ = saved_fields(candidate / name)
            np.testing.assert_allclose(x, y, atol=1.e-12, rtol=0)
            errors["Temperature"] = float(np.max(np.abs(a["Temperature"] - r["Temperature"])))
            assert errors["Temperature"] < 1.e-10
        else:
            ref, reason = load(reference, name)
            new, rejected = load(candidate, name)
            assert rejected == reason
            for key in ("nodes", "points"):
                np.testing.assert_allclose(new[key], ref[key], rtol=0, atol=1.e-12)
            for key, kind in (("U", "U"), ("RF", "force"), ("S", "S"),
                              ("PE", "E"), ("PEEQ", "E"), ("energy", "energy")):
                errors[key] = max(difference(kind, a, b) for a, b in zip(new[key], ref[key], strict=True))
        print(json.dumps({"project": name, "sha256": digest(reference), "max_absolute_errors": errors}))
