"""Work-conjugate finite-strain reduction; no shell solver admission."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agentfem.constitutive.finite_strain_plasticity import FiniteStrainJ2Logarithmic
from agentfem.constitutive.plane_stress import PlaneStressReduction, reduce_plane_stress
from agentfem.constitutive.user_material import MaterialPointInput
from agentfem.constitutive._surface_material import reduce_surface_material, integrate_surface_section


def request(F, *, scale=1.):
    law = FiniteStrainJ2Logarithmic(young=210000*scale, poisson=.3,
                                  yield_stress=250*scale, hardening_modulus=1000*scale)
    point = MaterialPointInput(np.eye(3), F, 1., .1, np.empty(0),
        law.state_schema.initial_state(), state_schema=law.state_schema)
    return law, point


def test_agrees_with_existing_planar_finite_strain_reduction():
    law, point = request(np.array([[1.02, .004, 0], [.003, 1.005, 0], [0, 0, 1.]]))
    surface = reduce_surface_material(law, point)
    planar = reduce_plane_stress(law, point,
        reduction=PlaneStressReduction(symmetry="reflection_symmetric"))
    np.testing.assert_allclose(surface.deformation_gradient, planar.deformation_gradient, atol=1e-10)
    np.testing.assert_allclose(surface.first_piola, planar.first_piola_stress, rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(surface.tangent[:4, :4], planar.in_plane_tangent, rtol=1e-8, atol=1e-5)


def test_rotated_plastic_response_and_fixed_history_tangent():
    law, point = request(np.diag([1.02, 1.005, 1.]))
    first = reduce_surface_material(law, point)
    old = first.material_response.state_new.copy()
    F = np.array([[1.03, .004, 0], [.003, 1.012, 0], [0, 0, 1.]])
    point = replace(point, deformation_gradient_old=first.deformation_gradient,
                    deformation_gradient_new=F, state_old=old)
    base = reduce_surface_material(law, point)
    Q = Rotation.from_rotvec([.7, -.8, .4]).as_matrix()
    rotated_point = replace(point, deformation_gradient_new=Q@F)
    rotated = reduce_surface_material(law, rotated_point)
    np.testing.assert_allclose(rotated.first_piola, Q@base.first_piola, rtol=1e-8, atol=1e-6)
    np.testing.assert_allclose(rotated.material_response.state_new, base.material_response.state_new,
                               rtol=1e-9, atol=1e-10)
    numerical = np.empty((6, 6))
    for column, (row, axis) in enumerate(np.ndindex(3, 2)):
        delta = np.zeros((3, 3)); delta[row, axis] = 1e-7
        plus = reduce_surface_material(law, replace(rotated_point, deformation_gradient_new=Q@F+delta))
        minus = reduce_surface_material(law, replace(rotated_point, deformation_gradient_new=Q@F-delta))
        numerical[:, column] = ((plus.first_piola-minus.first_piola)[:, :2]/2e-7).ravel()
    assert np.linalg.norm(numerical-rotated.tangent)/np.linalg.norm(numerical) < 2e-6
    np.testing.assert_array_equal(point.state_old, old)
    np.testing.assert_allclose(rotated.first_piola[:, 2], 0., atol=1e-5)


def test_unit_scaling_does_not_change_reduced_deformation():
    F = np.diag([1.02, 1.005, 1.])
    a, b = [reduce_surface_material(*request(F, scale=s)) for s in (1., 1e-6)]
    np.testing.assert_allclose(a.deformation_gradient, b.deformation_gradient, atol=1e-11)
    np.testing.assert_allclose(a.first_piola*1e-6, b.first_piola, rtol=1e-8, atol=1e-11)


def test_surface_batch_keeps_first_trial_and_iterated_lanes_in_order():
    from agentfem.constitutive._surface_material import _reduce_batch

    law, flat = request(np.eye(3))
    bent = replace(flat, deformation_gradient_new=np.diag([1.02, 1.005, 1.]))
    points = [flat, bent, flat]
    batch = _reduce_batch(law, points, 1e-11)
    assert batch[0].iterations == batch[2].iterations == 0 < batch[1].iterations
    for point, actual in zip(points, batch, strict=True):
        expected = reduce_surface_material(law, point)
        for name in ("deformation_gradient", "first_piola", "tangent"):
            np.testing.assert_allclose(getattr(actual,name),getattr(expected,name),
                                       rtol=1e-12,atol=1e-11)
        np.testing.assert_array_equal(actual.material_response.state_new,
                                      expected.material_response.state_new)


def test_surface_batch_never_approves_nonpositive_normal_stiffness():
    from agentfem.constitutive._surface_material import _initial_equilibria

    law, point = request(np.eye(3))
    value = law.update(point)
    bad = replace(value, consistent_tangent=-value.consistent_tangent)
    assert not _initial_equilibria([point], [bad], 1e-11)


def test_flat_array_sections_match_individual_sections_and_reject_nonaffine_layers():
    from agentfem.constitutive._surface_material import _flat_array_sections
    from agentfem.constitutive.material_array_batch import MaterialPointArrayBatchInput
    material,flat = request(np.eye(3))
    layers,thickness,offset = 5,.2,.01
    z = offset+np.polynomial.legendre.leggauss(layers)[0]*thickness/2
    # One initially stress-free section; the other yields, bends and rotates.
    f = np.tile(np.eye(3),(2,layers,1,1))
    f[1,:,0,0] += .02+z*.03
    f[1,:,1,0] += .008
    f[1] = Rotation.from_rotvec([.4,-.3,.15]).as_matrix()@f[1]
    req = MaterialPointArrayBatchInput(np.tile(np.eye(3),(2*layers,1,1)),f.reshape(-1,3,3),
        np.tile(flat.state_old,(2*layers,1)),material.state_schema,1.,.1)
    corrected,nm,stiffness,states = _flat_array_sections(material,req,layers,thickness,offset,1e-11)
    for row in range(2):
        ref = integrate_surface_section(material,[req._scalar_point(row*layers+j) for j in range(layers)],
                                       thickness=thickness,offset=offset)
        np.testing.assert_allclose(nm[row],ref.resultants.ravel(),rtol=2e-9,atol=5e-8)
        np.testing.assert_allclose(stiffness[row],ref.tangent,rtol=2e-8,atol=5e-6)
        for j,r in enumerate(ref.point_responses):
            np.testing.assert_allclose(corrected[row,j],r.deformation_gradient,rtol=0.,atol=5e-11)
            np.testing.assert_allclose(states[row,j],r.material_response.state_new,rtol=1e-9,atol=1e-10)
    f[0,2,0,0] += .003
    with pytest.raises(ValueError,match="affine"):
        _flat_array_sections(material,replace(req,deformation_gradient_new=f.reshape(-1,3,3)),
                             layers,thickness,offset,1e-11)


def test_owned_first_trial_cannot_change_gradients_or_history_on_retry():
    from agentfem.constitutive._surface_material import _reduce_batch

    law, flat = request(np.eye(3))
    bent = replace(flat, deformation_gradient_new=np.diag([1.02, 1.005, 1.]))
    original = [flat, bent]
    expected = [reduce_surface_material(law, p) for p in original]
    class ScribblesOnInputs:
        name, state_schema, tangent_convention = law.name, law.state_schema, law.tangent_convention
        def update(self, point):
            result = law.update(point)
            point.deformation_gradient_new[:] = 0.
            point.state_old[:] = -123.
            return result
        def update_batch(self, batch):
            return tuple(self.update(p) for p in batch.points)
    restored = []
    def fresh(i):
        restored.append(i)
        return replace(original[i])
    got = _reduce_batch(ScribblesOnInputs(), [replace(p) for p in original], 1e-11,
        fresh_point=fresh, gradients=np.stack([p.deformation_gradient_new for p in original]))
    assert restored == [1]
    for result, reference in zip(got, expected, strict=True):
        np.testing.assert_allclose(result.first_piola, reference.first_piola, atol=1e-11)
        np.testing.assert_allclose(result.tangent, reference.tangent, atol=1e-11)
        np.testing.assert_array_equal(result.material_response.state_new,reference.material_response.state_new)


def test_failure_preserves_old_request():
    law, point = request(np.diag([1.2, 1.1, .8]))
    old = point.state_old.copy()
    F = point.deformation_gradient_new.copy()
    with pytest.raises(RuntimeError, match="no state accepted"):
        reduce_surface_material(law, point, maximum_iterations=1)
    np.testing.assert_array_equal(point.state_old, old)
    np.testing.assert_array_equal(point.deformation_gradient_new, F)


def test_finite_plastic_section_against_independent_hencky_reference(record_property):
    from scipy.integrate import quad
    law = FiniteStrainJ2Logarithmic(young=210000., poisson=.3, yield_stress=250.)
    t, curvature = .2, .04
    C = law.young/(1-law.poisson)
    # Equibiaxial Hencky elasticity + isochoric perfect J2 plasticity:
    # tau11=tau22=clip(C*log(lambda), -Y, Y), P11=tau11/lambda.
    def nominal(z):
        stretch = 1+curvature*z
        return np.clip(C*np.log(stretch), -law.yield_stress, law.yield_stress)/stretch
    transitions = [(np.exp(sign*law.yield_stress/C)-1)/curvature for sign in (-1, 1)]
    reference = np.array([quad(lambda z, power=power: z**power*nominal(z), -t/2, t/2,
                              points=transitions, epsabs=1e-11)[0] for power in (0, 1)])
    observed = []
    for count in (5, 11, 31):
        z = .5*t*np.polynomial.legendre.leggauss(count)[0]
        points = [MaterialPointInput(np.eye(3), np.diag([1+curvature*x, 1+curvature*x, 1.]),
            1., .1, np.empty(0), law.state_schema.initial_state(), state_schema=law.state_schema) for x in z]
        response = integrate_surface_section(law, points, thickness=t)
        observed.append(response.resultants[:, 0, 0])
    record_property("finite_hencky_resultants", [x.tolist() for x in observed])
    record_property("independent_resultants", reference.tolist())
    assert abs(observed[-1][1]/reference[1]-1) < .005
    assert abs(observed[-1][1]-reference[1]) < abs(observed[0][1]-reference[1])
    # Small nonzero membrane force is physical in reference Piola measure,
    # not rounded away to mimic the small-strain symmetric section.
    assert abs(observed[-1][0]-reference[0]) < .005*law.yield_stress*t


def test_section_tangent_and_history_under_large_rigid_rotation(record_property):
    law, prototype = request(np.eye(3))
    count, thickness = 5, .2
    z = .5*thickness*np.polynomial.legendre.leggauss(count)[0]
    Q = Rotation.from_rotvec([.6, -.9, .2]).as_matrix()

    def integrate(generalized, previous=None, rotation=np.eye(3)):
        mid, gradient = generalized.reshape(2, 3, 2)
        points = []
        for i, position in enumerate(z):
            F = np.eye(3)
            F[:, :2] = mid+position*gradient
            F = rotation@F
            old = prototype if previous is None else replace(prototype,
                deformation_gradient_old=previous.point_responses[i].deformation_gradient,
                state_old=previous.point_responses[i].material_response.state_new)
            points.append(replace(old, deformation_gradient_new=F))
        return integrate_surface_section(law, points, thickness=thickness, relative_tolerance=1e-13)

    initial = np.array([[[1.01, 0], [0, 1.004], [0, 0]], [[.03, .001], [0, .02], [0, 0]]])
    old = integrate(initial)
    accepted = [r.material_response.state_new.copy() for r in old.point_responses]
    value = initial.copy(); value[0, 0, 0] += .008; value[1, 1, 1] += .01
    base = integrate(value, old)
    rotated = integrate(value, old, Q)
    np.testing.assert_allclose(rotated.resultants, np.einsum("ij,kjl->kil", Q, base.resultants),
                               rtol=1e-8, atol=1e-7)
    errors = []
    for h in (1e-5, 1e-6, 1e-7):
        numerical = np.empty((12, 12))
        for i in range(12):
            delta = np.zeros(12); delta[i] = h
            plus = integrate(value.ravel()+delta, old)
            minus = integrate(value.ravel()-delta, old)
            numerical[:, i] = ((plus.resultants-minus.resultants)/(2*h)).ravel()
        errors.append(float(np.linalg.norm(numerical-base.tangent)/np.linalg.norm(numerical)))
    record_property("tangent_step_sweep_1e5_1e6_1e7", errors)
    assert errors[1] < 2e-6
    for saved, response in zip(accepted, old.point_responses):
        np.testing.assert_array_equal(saved, response.material_response.state_new)


@pytest.mark.parametrize("options", [{"relative_tolerance": True}, {"relative_tolerance": 0.},
                                      {"maximum_iterations": 0}, {"maximum_iterations": True}])
def test_invalid_surface_policy_rejected(options):
    law, point = request(np.eye(3))
    with pytest.raises(ValueError):
        reduce_surface_material(law, point, **options)


def test_nonaffine_thickness_kinematics_rejected():
    law, point = request(np.eye(3))
    F = np.eye(3); F[0, 0] = 1.01
    with pytest.raises(ValueError, match="affine"):
        integrate_surface_section(law, (point, replace(point, deformation_gradient_new=F), point), thickness=.2)


def test_finite_section_history_replay_uses_identical_accepted_state():
    from agentfem._checkpoint_arrays import encode_tree, decode_tree
    law, prototype = request(np.eye(3))
    t, count = .2, 5
    z = .5*t*np.polynomial.legendre.leggauss(count)[0]
    points = [replace(prototype, deformation_gradient_new=np.diag([1+.03*x, 1+.03*x, 1.])) for x in z]
    accepted = integrate_surface_section(law, points, thickness=t)
    payload = {"gradients": np.array([p.deformation_gradient for p in accepted.point_responses]),
               "states": np.array([p.material_response.state_new for p in accepted.point_responses])}
    tree, arrays = encode_tree(payload)
    replay = decode_tree(tree, arrays)

    def resume(data):
        requests = [replace(prototype, deformation_gradient_old=data["gradients"][i],
            state_old=data["states"][i], deformation_gradient_new=np.diag([1+.025*x, 1+.025*x, 1.]))
            for i, x in enumerate(z)]
        return integrate_surface_section(law, requests, thickness=t)

    direct, restored = resume(payload), resume(replay)
    np.testing.assert_array_equal(direct.resultants, restored.resultants)
    np.testing.assert_array_equal(direct.tangent, restored.tangent)
    for a, b in zip(direct.point_responses, restored.point_responses):
        np.testing.assert_array_equal(a.material_response.state_new, b.material_response.state_new)


def test_section_offset_changes_moment_origin_not_layer_response():
    law, point = request(np.diag([1.02, 1.005, 1.]))
    requests = (point,)*5
    base = integrate_surface_section(law, requests, thickness=.2)
    offset = .07
    shifted = integrate_surface_section(law, requests, thickness=.2, offset=offset)
    np.testing.assert_allclose(shifted.resultants[0], base.resultants[0], atol=1e-12)
    np.testing.assert_allclose(shifted.resultants[1],
                               base.resultants[1]+offset*base.resultants[0], atol=1e-12)
    transform = np.block([[np.eye(6), offset*np.eye(6)], [np.zeros((6, 6)), np.eye(6)]])
    np.testing.assert_allclose(shifted.tangent, transform.T@base.tangent@transform,
                               rtol=1e-12, atol=1e-10)
    for a, b in zip(base.point_responses, shifted.point_responses):
        np.testing.assert_array_equal(a.material_response.state_new, b.material_response.state_new)

    # Returned coordinates belong to the caller, not to the shared rule.
    expected_z, expected_w = base.z.copy(), base.weights.copy()
    base.z[:] = base.weights[:] = 0.
    fresh = integrate_surface_section(law, requests, thickness=.2)
    np.testing.assert_array_equal(fresh.z, expected_z)
    np.testing.assert_array_equal(fresh.weights, expected_w)


def test_reduced_tangent_transforms_with_spatial_rotation():
    law, point = request(np.array([[1.02, .002, 0], [.003, 1.005, 0], [0, 0, 1.]]))
    base = reduce_surface_material(law, point, relative_tolerance=1e-13)
    Q = Rotation.from_rotvec([.6, -.9, .2]).as_matrix()
    rotated = reduce_surface_material(law, replace(point,
        deformation_gradient_new=Q@point.deformation_gradient_new), relative_tolerance=1e-13)
    transform = np.kron(Q, np.eye(2))
    np.testing.assert_allclose(rotated.tangent, transform@base.tangent@transform.T,
                               rtol=1e-8, atol=1e-5)


def test_finite_section_zero_force_moment_unloading_from_fixed_history(record_property):
    law = FiniteStrainJ2Logarithmic(young=210000., poisson=.3, yield_stress=250.)
    thickness, count = .2, 31
    z = .5*thickness*np.polynomial.legendre.leggauss(count)[0]
    prototype = MaterialPointInput(np.eye(3), np.eye(3), 1., .1, np.empty(0),
        law.state_schema.initial_state(), state_schema=law.state_schema)

    def response(values, previous=None):
        points = []
        for i, position in enumerate(z):
            stretch = values[0]+position*values[1]
            point = prototype if previous is None else replace(prototype,
                deformation_gradient_old=previous.point_responses[i].deformation_gradient,
                state_old=previous.point_responses[i].material_response.state_new)
            points.append(replace(point, deformation_gradient_new=np.diag([stretch, stretch, 1.])))
        return integrate_surface_section(law, points, thickness=thickness, relative_tolerance=1e-13)

    loaded = response([1., .04])
    old = [p.material_response.state_new.copy() for p in loaded.point_responses]
    values = np.array([1., .03])
    # Two section equilibrium equations only; this is not a global shell solve.
    basis = np.zeros((12, 2))
    basis[[0, 3], 0] = 1.
    basis[[6, 9], 1] = 1.
    for iteration in range(12):
        unloaded = response(values, loaded)
        residual = basis.T@unloaded.resultants.ravel()
        if np.linalg.norm(residual) < 1e-8:
            break
        values -= np.linalg.solve(basis.T@unloaded.tangent@basis, residual)
    else:
        pytest.fail("Finite-section unloading did not reach zero force and moment")
    assert 0 < values[1] < .04
    np.testing.assert_allclose(unloaded.resultants, 0., atol=1e-8)
    for original, candidate, saved in zip(loaded.point_responses, unloaded.point_responses, old):
        np.testing.assert_array_equal(original.material_response.state_new, saved)
        np.testing.assert_allclose(candidate.material_response.state_new, saved, atol=1e-11)
    record_property("finite_section_unloaded_mid_stretch_curvature", values.tolist())
    record_property("finite_section_unload_iterations", iteration)
