# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Solved hot-cylinder temperature and thermal stress against closed forms."""
from math import pi
import numpy as np
from mpi4py import MPI

from .. import constitutive, eigenstrains, fields, mesh, models, results, studies, units
from ..constitutive import elasticity
from .elasticity_3d import Elasticity3DBenchmark

REFERENCE = 'https://www.solids4foam.com/tutorials/more-tutorials/solid-mechanics/thermoelasticity/hotCylinder.html'


def thermal_cylinder_benchmark(*, radial_cells=16, angular_cells=64,
                               metric_degree=6, field_degree=2, output=None, comm=MPI.COMM_WORLD):
    """Return analytical evidence and a standard Result from sequential Steps.

    Temperature and stress are solved, not prescribed from the reference.
    Geometry stays quadratic. Set field_degree=3 for cubic temperature and
    displacement. The error integral is evaluated on the unsmoothed solution.
    """
    for name, value, minimum in (('radial_cells', radial_cells, 1),
                                  ('angular_cells', angular_cells, 2),
                                  ('metric_degree', metric_degree, 4)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}.')
    if (isinstance(field_degree, (bool, np.bool_))
            or not isinstance(field_degree, (int, np.integer))
            or field_degree not in (2, 3)):
        raise ValueError("field_degree must be the integer 2 or 3.")
    field_degree = int(field_degree)
    ri, ro, young, nu, alpha = .5, .7, 200.e9, .3, 1.e-5

    def mapping(p):
        radius, angle, z = p
        return np.asarray((radius*np.cos(angle), radius*np.sin(angle), z))

    domain = mesh.mapped_grid(
        axes=(np.linspace(ri, ro, 2*radial_cells+1),
              np.linspace(0., pi/2., 2*angular_cells+1), np.linspace(0., 1., 3)),
        mapping=mapping, cell_type='hexahedron', geometry_degree=2, comm=comm)
    inner = mesh.boundary(domain, lambda x: np.isclose(np.hypot(x[0], x[1]), ri), name='inner', tag=1)
    outer = mesh.boundary(domain, lambda x: np.isclose(np.hypot(x[0], x[1]), ro), name='outer', tag=2)
    material = constitutive.thermoelastic(young=young, poisson=nu, density=1.,
        thermal_expansion=alpha, conductivity=1., specific_heat=1., reference_temperature=300.)
    heat = models.create(study=studies.steady_heat_transfer(dimension=3), mesh=domain, units=units.si())
    temperature = heat.field(fields.temperature(domain, degree=field_degree, value=300.))
    heat.material(material)
    heat.prescribed_temperature(temperature, on=inner, value=400.)
    heat.prescribed_temperature(temperature, on=outer, value=300.)
    heat.step(target=temperature).solve_result()

    study = studies.static_solid(dimension=3)
    solid = models.create(study=study, mesh=domain, units=units.si())
    u = solid.field(fields.displacement(domain, degree=field_degree))
    target_temperature = solid.field(fields.temperature(domain, degree=field_degree, value=300.))
    solid.material(material)
    solid.fix(u, on=mesh.face(domain, axis='x', value=0., tag=3), component=0)
    solid.fix(u, on=mesh.face(domain, axis='y', value=0., tag=4), component=1)
    solid.fix(u, on=lambda x: np.ones(x.shape[1], dtype=bool), component=2)
    solid.eigenstrain(eigenstrains.thermal(target_temperature))
    stage = solid.stage('steady-heat-to-solid')
    stage.predefine(target_temperature, temperature, method='interpolate')
    with stage.field_transaction(displacement=u):
        step = solid.step(target=u, configuration=stage)
        result = step.solve_result(
            field_variables=('S', 'E_TOTAL', 'E_EIGEN', 'E_MECH', 'MISES', 'SENER'))
        result.add_field('TEMP', target_temperature.value, unit='K',
                         description='Solved temperature consumed by the solid step.')
        if output is not None:
            results.complete_result(step, result, output=output, strict_output=True)

    evidence = assess_thermal_cylinder(solid,u,target_temperature,material,radii=(ri,ro),
        temperatures=(400.,300.),expansion=alpha,young=young,poisson=nu,radial_cells=radial_cells,
        angular_cells=angular_cells,metric_degree=metric_degree)
    result.metadata['thermal_cylinder_reference'] = evidence.as_dict()
    return evidence, result


def assess_thermal_cylinder(model, u, temperature, material, *, radii, temperatures,
                            expansion, young, poisson, radial_cells, angular_cells, metric_degree=6):
    """Compare already-solved fields, without constructing or advancing a model."""
    domain, study, comm = model.mesh, model.study, model.mesh.comm
    ri, ro = radii
    inner, outer = temperatures
    delta = inner-outer
    if outer != material.reference_temperature:
        raise ValueError("The thermal-stress reference requires a stress-free outer temperature.")
    from ..constitutive.quadrature import QuadratureField
    sites = QuadratureField.create(domain, name="audit", degree=metric_degree)
    x = sites.owned_physical_points
    weights = sites.owned_physical_weights().reshape(x.shape[:2])
    r = np.hypot(x[..., 0], x[..., 1])
    er = x.copy()
    er[..., 2] = 0.
    er /= r[..., None]
    et = np.stack((-er[..., 1], er[..., 0], er[..., 2]), axis=-1)
    sigma = sites.evaluate_owned(
        elasticity.stress(u, material, study=study)
        - elasticity.thermal_expansion_stress(temperature, material, study=study))
    computed = sites.evaluate_owned(temperature.value)
    logarithm = np.log(ro/ri)
    factor = expansion*young*delta/(2.*(1.-poisson)*logarithm)
    common = ri**2/(ro**2-ri**2)*logarithm
    radial = factor*(-np.log(ro/r)-common*(1.-ro**2/r**2))
    hoop = factor*(1.-np.log(ro/r)-common*(1.+ro**2/r**2))
    exact_temperature = outer+delta*np.log(ro/r)/logarithm

    def normal(direction):
        return np.einsum("...i,...ij,...j->...", direction, sigma, direction)

    def norm(value):
        local = np.sum(weights*np.square(value))
        return np.sqrt(comm.allreduce(local, op=MPI.SUM))

    if delta == 0.:
        # The analytical stress is exactly zero: relative error is undefined.
        # Use dimensional RMS errors, with an independent 1e-8 K numerical
        # budget propagated through the constrained thermoelastic modulus.
        volume_root = norm(1.)
        temperature_budget = 1.e-8
        return Elasticity3DBenchmark('thermal_cylinder', REFERENCE, comm.size, {
            'temperature_rms_error_K': norm(computed-outer)/volume_root,
            'stress_rms_Pa': norm(np.linalg.norm(sigma, axis=(-2, -1)))/volume_root,
        }, {'temperature_rms_error_K': temperature_budget,
            'stress_rms_Pa': np.sqrt(3.)*young*abs(expansion)*temperature_budget/(1.-2.*poisson)},
            dict(kind='isothermal stress-free null test', radial_cells=radial_cells,
                 angular_cells=angular_cells, metric_degree=metric_degree))
    quantities = {
        'temperature_relative_l2': norm(computed-exact_temperature)/norm(delta),
        'radial_stress_relative_l2': norm(normal(er)-radial)/norm(radial),
        'hoop_stress_relative_l2': norm(normal(et)-hoop)/norm(hoop),
    }
    evidence = Elasticity3DBenchmark('thermal_cylinder', REFERENCE, comm.size, quantities,
        {name: .01 for name in quantities},
        dict(kind='unsmoothed volume L2', radial_cells=radial_cells, angular_cells=angular_cells,
             geometry_degree=2, field_degree=int(u.space.ufl_element().degree), metric_degree=metric_degree,
             temperature_reference='T_outer+(T_inner-T_outer)*log(ro/r)/log(ro/ri)', axial_condition='plane strain'))
    return evidence
