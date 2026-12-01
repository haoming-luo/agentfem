# SPDX-License-Identifier: Apache-2.0
"""Independent weak-boundary total-energy screen on a conducting creep rod."""
from pathlib import Path
import runpy
import json
import numpy as np
import ufl
from dolfinx import fem, mesh as dmesh
from dolfinx.fem import petsc as fem_petsc
from agentfem.constitutive.quadrature import QuadratureField


def conducting_evidence(cell_counts=(8, 16, 32)):
    helpers = runpy.run_path(str(Path(__file__).resolve().parents[1]/
                                 "tests/test_creep_heat_nonuniform_reference.py"))
    alpha, capacity, beta, young, nu, conductivity = (helpers[key] for key in
        ("ALPHA", "CAPACITY", "BETA", "YOUNG", "NU", "CONDUCTIVITY"))
    evidence = []
    for nx in cell_counts:
        step = helpers["make_step"](nx, 64)
        domain, measure = step.state.domain, step.state.measure
        scalar = QuadratureField.create(domain, name="INDEPENDENT_ENERGY",
            degree=step.state.degree, scheme=step.state.scheme, value_shape=())
        integral = fem.form(scalar.function*measure)
        def integrate(values, scalar=scalar, integral=integral):
            scalar.assign(np.asarray(values))
            return float(fem.assemble_scalar(integral))
        def compliance(stress):
            return ((1.+nu)*stress-nu*np.trace(stress,axis1=1,axis2=2)[:,None,None]*np.eye(3))/young
        step.state.refresh_response(step.state.evaluate_strain(step._strain_evaluator),
            step.material, temperature_values=step._temperature_values())
        def capture(step=step):
            return (step.state.stress.values.copy(),
                    step.state.evaluate_strain(step._strain_evaluator).copy(),
                    step.state.creep_strain.values.copy(),step._temperature_values().copy())
        def contract(a,b):
            return np.einsum("nij,nij->n",a,b)
        old = capture()
        old_temperature = step.temperature.value.copy()
        # Work on the right face only, selected geometrically rather than by
        # the solver's stored reaction or energy diagnostics.
        facets = dmesh.locate_entities_boundary(domain, 2,
            lambda x: np.isclose(x[0], helpers["LENGTH"], rtol=0., atol=1e-12))
        tags = dmesh.meshtags(domain, 2, facets, np.ones(len(facets),dtype=np.int32))
        right = ufl.Measure("ds", domain=domain, subdomain_data=tags)
        boundary_u = fem.form(step.solution[0]*right(1))
        face_before = float(fem.assemble_scalar(boundary_u))
        flux_form = fem.form(-conductivity*ufl.dot(ufl.grad(step.temperature.value),
                              ufl.FacetNormal(domain))*ufl.ds(domain=domain))
        test = ufl.TestFunction(step.temperature.space)
        # scalar stores physical mechanical heat, not an existing heat ledger.
        dt = 2./64
        residual_form = fem.form((capacity*(step.temperature.value-old_temperature)/dt*test
            +conductivity*ufl.inner(ufl.grad(step.temperature.value),ufl.grad(test))
            -scalar.function*test)*measure)
        boundary_volume_form = fem.form((capacity*(step.temperature.value-old_temperature)/dt
                                        -scalar.function)*test*measure)
        boundary = np.unique(np.concatenate([bc.dof_indices()[0] for bc in step._heat_coupling.bcs]))
        balances, works, reaction_sum, flux_sum = [], [], 0., 0.
        flux_errors, reaction_magnitudes = [], []
        discrepancies, boundary_volume_sum = [], 0.
        for time in np.linspace(0.,2.,65)[1:]:
            step.solve(until=float(time))
            stress,strain,creep,temperature = capture()
            s0,e0,c0,t0 = old
            ds,dt_values = stress-s0,temperature-t0
            tr = np.trace(ds,axis1=1,axis2=2)
            dissipation_density = contract(stress,creep-c0)
            change = integrate(.5*contract(stress+s0,compliance(ds))+
                alpha*(temperature*tr+np.trace(s0,axis1=1,axis2=2)*dt_values)+capacity*dt_values)
            defect = integrate(.5*contract(ds,compliance(ds))+alpha*dt_values*tr)
            dissipation = integrate(dissipation_density)
            work = integrate(contract(stress,strain-e0))
            scalar.assign((beta*dissipation_density-alpha*temperature*tr)/dt)
            residual = fem_petsc.assemble_vector(residual_form)
            try:
                outward = -dt*float(np.sum(residual.array_r[boundary]))
            finally:
                residual.destroy()
            face = float(fem.assemble_scalar(boundary_u))
            independent_work = helpers["STRESS"]*(face-face_before)
            scale = max(abs(change),abs(outward),abs(dissipation),abs(work),1e-8)
            balances.append(abs(change+outward+(1.-beta)*dissipation+defect-work)/scale)
            works.append(abs(independent_work-work)/max(abs(work),1e-8))
            reaction_sum += outward
            flux = dt*float(fem.assemble_scalar(flux_form))
            boundary_volume = fem_petsc.assemble_vector(boundary_volume_form)
            try:
                predicted_difference = dt*float(np.sum(boundary_volume.array_r[boundary]))
            finally:
                boundary_volume.destroy()
            discrepancies.append(abs(flux-outward-predicted_difference)/max(abs(outward),1e-8))
            boundary_volume_sum += predicted_difference
            flux_sum += flux
            flux_errors.append(abs(flux-outward))
            reaction_magnitudes.append(abs(outward))
            old = (stress,strain,creep,temperature)
            old_temperature.x.array[:] = step.temperature.value.x.array
            face_before = face
        evidence.append({"cells":nx,"balance":max(balances),"work":max(works),
            "weak_outflow_J":reaction_sum,"gradient_outflow_J":flux_sum,
            "flux_difference":abs(flux_sum-reaction_sum)/abs(reaction_sum),
            "flux_history_l1":sum(flux_errors)/sum(reaction_magnitudes),
            "boundary_volume_J":boundary_volume_sum,"identity_max_error":max(discrepancies)})
    return evidence


def test_conducting_total_energy_and_flux_refinement(record_property):
    evidence = conducting_evidence()
    record_property("conducting_total_energy",json.dumps(evidence))
    assert max(row["balance"] for row in evidence) < 1e-7
    assert max(row["work"] for row in evidence) < 1e-8
    assert np.all(np.diff([row["flux_difference"] for row in evidence]) < 0.)
    assert evidence[-1]["flux_difference"] < .1


def test_boundary_volume_explains_raw_flux_discrepancy(record_property):
    """Separate diagnostic; does not replace the original coarse-grid gate."""
    evidence = conducting_evidence((8, 16, 32, 64, 128))
    record_property("boundary_flux_diagnostic",json.dumps(evidence))
    assert max(row["identity_max_error"] for row in evidence) < 1e-7
    assert max(row["balance"] for row in evidence) < 1e-7
    assert max(row["work"] for row in evidence) < 1e-8
    # Confirm the asymptotic direction only after identifying the actual term;
    # the original 8/16/32 monotonicity requirement remains visibly failed.
    assert np.all(np.diff([row["flux_difference"] for row in evidence[-3:]]) < 0.)
