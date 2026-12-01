# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent total-energy screen; original solver/result channels unchanged."""
from pathlib import Path
import json
import runpy

import numpy as np
import pytest
import ufl
from dolfinx import fem, mesh as dmesh

from test_thermo_energy_derivation import compliance


@pytest.mark.parametrize("mode", ["traction", "relaxation", "cycle"])
def test_independent_insulated_structural_first_law(mode, record_property):
    make_step = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                   "tests/test_creep_heat_feedback.py"))["make_step"]
    alpha, capacity, beta = 1.e-5, 4.e6, .9
    refinements = []
    for per_leg in (16, 32, 64):
        count = 4*per_leg if mode == "cycle" else per_leg
        step = make_step(count, alpha=alpha, heat_capacity=capacity,
            fraction=0. if mode == "cycle" else beta,
            creep_coefficient=0. if mode == "cycle" else 1.e-3,
            restrained=mode == "relaxation",
            coupling_options={"heat_capacity_basis":"constant_stress"})
        if mode == "cycle":
            step.solution.x.array[:] = 0.
            step.amplitude = lambda time: float(np.interp(time,
                [0., .5, 1., 1.5, 2.], [0., 1., 0., -1., 0.]))
        domain = step.state.domain
        facets = dmesh.locate_entities_boundary(domain, 2, lambda x: np.isclose(x[0], 1.))
        tags = dmesh.meshtags(domain, 2, facets, np.ones(len(facets), dtype=np.int32))
        ds = ufl.Measure("ds", domain=domain, subdomain_data=tags)
        face_u = fem.form(step.solution[0]*ds(1))
        step.state.refresh_response(step.state.evaluate_strain(step._strain_evaluator),
                                    step.material, temperature_values=step._temperature_values())
        def state(step=step, face_u=face_u):
            return (np.mean(step.state.stress.values, axis=0),
                    np.mean(step.state.evaluate_strain(step._strain_evaluator), axis=0),
                    np.mean(step.state.creep_strain.values, axis=0),
                    float(np.mean(step.temperature.value.x.array)),
                    float(fem.assemble_scalar(face_u)))
        old = state()
        errors, boundary_errors, defects = [], [], []
        for time in np.linspace(0., 2., count+1)[1:]:
            step.solve(until=float(time))
            new = state()
            s, e, c, temperature, right_u = new
            old_s, old_e, old_c, old_temperature, old_u = old
            delta_s, delta_t = s-old_s, temperature-old_temperature
            delta_u = (.5*np.sum((s+old_s)*compliance(delta_s)) +
                       alpha*(temperature*np.trace(delta_s)+np.trace(old_s)*delta_t) +
                       capacity*delta_t)
            dissipation = np.sum(s*(c-old_c))
            defect = .5*np.sum(delta_s*compliance(delta_s))+alpha*delta_t*np.trace(delta_s)
            work = np.sum(s*(e-old_e))
            traction = (0. if mode == "relaxation" else
                        1.e8*(step.amplitude(time) if mode == "cycle" else 1.))
            boundary_work = traction*(right_u-old_u)
            conversion = 0. if mode == "cycle" else beta
            scale = max(abs(delta_u), abs(dissipation), abs(work), 1.)
            errors.append(abs(delta_u+(1.-conversion)*dissipation+defect-work)/scale)
            boundary_errors.append(abs(boundary_work-work)/max(abs(work), 1.))
            defects.append(abs(defect))
            old = new
        refinements.append({"windows":count, "balance":max(errors),
            "boundary_work":max(boundary_errors), "defect_abs_sum":sum(defects)})
    record_property("independent_structural_energy", json.dumps(refinements))
    assert max(row["balance"] for row in refinements) < 1.e-7
    assert max(row["boundary_work"] for row in refinements) < 1.e-8
    if mode != "traction":
        assert np.all(np.diff([row["defect_abs_sum"] for row in refinements]) < 0.)
