# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent SI histories and failed-window checks for installed material steps."""
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

from nonlinear_verification import saved_fields
from solid_verification import difference, ordering


PROJECTS = ("creep-isothermal", "creep-heated", "creep-adiabatic", "creep-conducting",
            "creep-expansion", "maxwell-cold", "maxwell-hot")
COUPLED = {"creep-adiabatic", "creep-conducting", "creep-expansion"}
TIMES = np.arange(1, 9) / 4


def source(name):
    family, mode = name.split("-")
    template = Path(__file__).with_name(family + ".py").read_text(encoding="utf-8")
    if family == "creep":
        return template.replace('THERMAL = "adiabatic"', f'THERMAL = "{mode}"')
    return template.replace("TEMPERATURE = 420.", "TEMPERATURE = 400." if mode == "cold" else "TEMPERATURE = 420.")


def snapshot(step):
    state = step.state
    heat = getattr(step, "_heat_coupling", None)
    return (step.accepted_time, list(step.accepted_increments), list(step.energy_history),
            step.solution.x.array.copy(), state.snapshot(), state.stress.values.copy(),
            state.tangent.values.copy(), None if heat is None else heat.snapshot(full=True))


def reject(step, time, *, exhaust=False):
    before = snapshot(step)
    if exhaust:
        policy = step._heat_coupling.policy
        iterations = policy["max_iterations"]
        policy["max_iterations"] = 1
    else:
        record = step._record_energy

        def interrupt(*args, **kwargs):
            record(*args, **kwargs)
            raise RuntimeError("interrupted after energy integration")

        step._record_energy = interrupt
    try:
        step.solve(until=time)
    except RuntimeError as error:
        assert ("did not converge" if exhaust else "interrupted after energy integration") in str(error), error
    else:
        raise AssertionError("A failed window was accepted")
    finally:
        if exhaust:
            policy["max_iterations"] = iterations
        else:
            del step._record_energy
    np.testing.assert_equal(snapshot(step), before)


def history(factory, name, *, retry, continuous=False):
    step = factory()
    frames = []

    def capture():
        assert step.accepted_time == TIMES[len(frames)]
        state, row = step.state, step.energy_history[-1]
        values = {"U": step.solution.x.array.reshape(-1, 3),
                  "RF": step.reaction_field().x.array.reshape(-1, 3), "S": state.stress.values}
        if name.startswith("creep"):
            values.update(CE=state.creep_strain.values, CEEQ=state.equivalent_creep_strain.values.reshape(-1),
                          energy=[row.elastic_strain_energy, row.creep_dissipation, row.internal_energy])
            if step.temperature is not None:
                values["T"] = step.temperature.value.x.array
            if name in COUPLED:
                heat = step._heat_coupling.history[-1]
                assert max(heat["heat_balance_relative"], heat["free_thermal_residual_relative"]) < 1.e-8
                values["heat"] = [heat["generated_heat_increment"], heat["thermal_storage_increment"],
                                  heat["boundary_heat_outflow_increment"]]
                if name == "creep-expansion":
                    values["reversible"] = heat["reversible_heat_increment"]
        else:
            values.update(state.state.snapshot())
            values["energy"] = [row.stored_energy, row.viscous_dissipation, row.material_work]
        frames.append({k: np.array(v, copy=True) for k, v in values.items()})

    if continuous:
        if retry:
            raise ValueError("Fault injection requires explicit solve boundaries.")
        def observe(event):
            if event.kind == "increment_converged":
                capture()
        step.progress = observe
        step.solve()
    else:
        for i, time in enumerate(TIMES):
            if retry and i == 2 and name in COUPLED:
                reject(step, time, exhaust=True)
            if retry and i == 5:
                reject(step, time)
            step.solve(until=time)
            capture()
    assert len(frames) == len(TIMES)
    assert step.last_solve_info.completed_step and len(step.accepted_increments) == len(step.energy_history) == 8
    data = {key: np.stack([frame[key] for frame in frames]) for key in frames[0]}
    data["nodes"] = step.solution.function_space.tabulate_dof_coordinates().copy()
    data["points"] = step.state.stress.owned_physical_points.reshape(-1, 3)
    if "T" in data:
        data["thermal_nodes"] = step.temperature.value.function_space.tabulate_dof_coordinates().copy()
    return data


def challenge(project):
    if (project / "case.py").read_bytes() != source(project.name).encode():
        raise ValueError("Expected an unmodified local validation fixture.")
    factory = runpy.run_path(str(project / "case.py"))["specimen"]
    clean = history(factory, project.name, retry=False)
    retried = history(factory, project.name, retry=True)
    for key, ref in clean.items():
        np.testing.assert_array_equal(retried[key], ref, err_msg=key)
    validate(clean, project.name)
    np.savez(project.parent / (project.name + ".npz"), **clean)
    return "Rollback and retry passed: " + project.name


def maxwell_reference(hot):
    """Exact branch stress and work for each piecewise-linear strain segment."""
    tau = 10. ** (-20. / (80. + 20.)) if hot else 1.
    a = .25 / tau
    weight = -math.expm1(-a) / a
    q = old = work = 0.
    for strain in np.interp(TIMES, [0., .5, 1.25, 1.75, 2.], [0., .001, .001, 0., 0.]):
        delta = strain - old
        work += 1.e9 * delta * (.3 * (strain + old) + .4 * (weight * q + delta * (1. - weight) / a))
        q = math.exp(-a) * q + delta * weight
        old = strain
        stored = .5e9 * (.6 * strain**2 + .4 * q**2)
        yield strain, .4e9 * q, stored, work


def same(kind, actual, expected):
    return difference(kind, actual, np.broadcast_to(expected, actual.shape))


def validate(data, name):
    xyz, points = data["nodes"], data["points"]
    creep = name.startswith("creep")
    cooled = name == "creep-conducting"
    area, length = (1.e-6, .01) if cooled else (.02, 1.)
    volume = area * length
    assert xyz.shape == (12, 3) and points.shape == (16 if creep else 48, 3)
    assert data["S"].shape == (8, len(points), 3, 3)
    t = 420. if name == "creep-heated" else 400.
    p = 0.
    branch = maxwell_reference(name == "maxwell-hot")
    for i in range(8):
        if not creep:
            eps, q, stored, work = next(branch)
            stress, lateral = .6e9 * eps + q, -.25 * eps
            same("E", data["strain"][i], np.diag([eps, lateral, lateral]))
            same("S", data["bulk_overstress"][i], q / 3.)
            same("S", data["shear_overstress"][i], np.diag([2., -1., -1.]) * (q / 3.))
            same("S", data["dissipated_energy"][i], work - stored)
            energy = volume * np.array([stored, work - stored, work])
        else:
            stress = 100.e6
            last = t
            if name == "creep-adiabatic":
                # Backward Euler: a scalar root, independent of the FE staggered iterations.
                from scipy.optimize import brentq
                t = brentq(lambda x, last=last, stress=stress: x - last - .9 * stress * .25 * rate(x) / 40000.,
                           last, 420., xtol=1.e-13)
            if name == "creep-expansion":
                t += .9 * stress * .001 * .25 / 4.e6
                same("energy", data["reversible"][i], 0.)
            if cooled:
                # Two equal linear elements; only the central plane is free.
                capacity = 40000. * length / 3. / .25
                t = 400. + (capacity * (last - 400.) + .9 * stress * .001 * length / 2.) / (
                    capacity + 4. * 10. / length)
            dp = .25 * (.001 if cooled or name == "creep-expansion" else rate(t))
            p += dp
            if name != "creep-isothermal":
                x = data["thermal_nodes"][:, 0]
                target = np.where(np.isclose(x, length / 2.), t, 400.) if cooled else t
                np.testing.assert_allclose(data["T"][i], target, rtol=0, atol=1.e-8)
            if name in COUPLED:
                generated = .9 * stress * dp * volume
                cv = 4.e6 if name == "creep-expansion" else 40000.
                storage = (t - last) * cv * volume * (.5 if cooled else 1.)
                same("energy", data["heat"][i], [generated, storage, generated - storage])
            same("E", data["CE"][i], np.diag([p, -.5*p, -.5*p]))
            same("E", data["CEEQ"][i], p)
            thermal = 1.e-5 * (t - 400.) if name == "creep-expansion" else 0.
            eps, lateral = .0005 + p + thermal, -.00015 - .5*p + thermal
            energy = volume * stress * np.array([.00025, p, .00025 + p])
        same("energy", data["energy"][i], energy)
        same("U", data["U"][i], xyz * [eps, lateral, lateral])
        same("S", data["S"][i], np.diag([stress, 0., 0.]))
        same("force", data["RF"][i, np.abs(xyz[:, 0]) < 1.e-12].sum(axis=0), [-area*stress, 0., 0.])


def rate(kelvin):
    return .001 * math.exp(40000. / 8.31446261815324 * (1. / 400. - 1. / kelvin))


KINDS = {"U": "U", "RF": "force", "S": "S", "CE": "E", "CEEQ": "E",
         "strain": "E", "shear_overstress": "S", "bulk_overstress": "S",
         "dissipated_energy": "S", "energy": "energy", "heat": "energy", "reversible": "energy"}


def load(root, name):
    with np.load(root / (name + ".npz"), allow_pickle=False) as saved:
        data = dict(saved)
    validate(data, name)
    sites = {"nodes": ("U", "RF"), "thermal_nodes": ("T",),
             "points": ("S", "CE", "CEEQ", "strain", "shear_overstress", "bulk_overstress", "dissipated_energy")}
    for key, fields in sites.items():
        if key in data:
            indices = ordering([tuple(x) for x in data[key].round(12)])
            data[key] = data[key][indices]
            for field in fields:
                if field in data:
                    data[field] = data[field][:, indices]
    return data


def check(project, mode):
    name = project.name
    data = load(project.parent, name)
    path, = project.glob("outputs/*/result.json")
    metadata = json.loads(path.read_text(encoding="utf-8"))["metadata"]
    solve = metadata["solve"]
    assert solve["completed_step"] and len(solve["increments"]) == len(solve["attempts"]) == 8
    expected = "petsc_ksp" if mode == "petsc" else "scipy.sparse.linalg.splu"
    assert metadata["step"]["equilibrium"]["algebra"] == expected
    xyz, nodes, cells = saved_fields(project)
    np.testing.assert_allclose(xyz, data["nodes"], rtol=0, atol=1.e-12)
    for key in ("U", "RF"):
        difference(KINDS[key], nodes[key], data[key][-1])
    if "T" in data:
        np.testing.assert_allclose(xyz, data["thermal_nodes"], rtol=0, atol=1.e-12)
        np.testing.assert_allclose(nodes["Temperature"].reshape(-1), data["T"][-1], rtol=0, atol=1.e-8)
    fields = {"S_CELL": "S"}
    if name.startswith("creep"):
        fields.update(CE_CELL="CE", CEEQ_CELL="CEEQ")
    else:
        fields.update(E_CELL="strain", VDENER_CELL="dissipated_energy")
    for key, quantity in fields.items():
        # The mechanical solution is uniform, including across the cooled specimen.
        values = cells[key].reshape(len(cells[key]), -1)
        same(KINDS[quantity], values, data[quantity][-1, 0].reshape(-1))
    return {"project": name, "increments": 8, "points": len(data["points"]),
            "rollback": ["energy_commit"] + (["coupling_exhaustion"] if name in COUPLED else [])}


def compare_fields(ref, other):
    assert set(ref) == set(other)
    errors = {}
    for key, values in ref.items():
        if key in KINDS:
            errors[key] = max(difference(KINDS[key], x, y)
                              for x, y in zip(other[key], values, strict=True))
        else:
            np.testing.assert_allclose(other[key], values, rtol=0, atol=1.e-8 if key == "T" else 1.e-12)
            if key == "T":
                errors[key] = float(np.max(np.abs(other[key] - values)))
    return errors


def compare(reference, candidate):
    for name in PROJECTS:
        digest = hashlib.sha256(source(name).encode()).hexdigest()
        for root in (reference, candidate):
            assert hashlib.sha256((root / name / "case.py").read_bytes()).hexdigest() == digest
        ref, other = load(reference, name), load(candidate, name)
        errors = compare_fields(ref, other)
        print(json.dumps({"project": name, "sha256": digest, "max_absolute_errors": errors}))
