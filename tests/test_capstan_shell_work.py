"""Known cylindrical membrane traction, actual shell virtual rotation about y."""

import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem.operators._finite_shell import shell_face_position
from test_linear_shell_foundation import roof
from tools.verify_capstan import wrap, stick_cycle


def test_belt_contact_forward_inverse_and_elastic_slip():
    for sign in (-1, 1):
        wrap(sign)
    stick_cycle()


@pytest.mark.parametrize("offset", [-0.39, 0.0, 0.39])
def test_cylindrical_shell_traction_arm(offset):
    domain, W, _, _ = roof(2, flat=True, comm=MPI.COMM_SELF)
    q, spin = fem.Function(W), fem.Function(W)
    spin.sub(1).interpolate(lambda x: np.broadcast_to([[0.0], [1.0], [0.0]], x.shape))
    X = ufl.SpatialCoordinate(domain)
    radius, width, beta, mu, inlet = 5.0, 5.0, np.pi / 2, 0.144, 100.0
    angle = beta * X[0]
    n = ufl.as_vector((ufl.cos(angle), 0.0, ufl.sin(angle)))
    t = ufl.as_vector((-ufl.sin(angle), 0.0, ufl.cos(angle)))
    mid = radius * n + ufl.as_vector((0.0, width * X[1], 0.0))
    face = shell_face_position(q, n, signed_offset=offset, reference_position=mid)
    p = inlet * ufl.exp(mu * angle) / (width * radius)
    measure = ufl.dx(domain=domain, metadata={"quadrature_degree": 8})
    for traction, expected in (
        (p * n, 0.0),
        (-mu * p * t, offset * inlet * np.expm1(mu * beta)),
    ):
        work = ufl.dot(traction, face) * (width * radius * beta) * measure
        actual = fem.assemble_scalar(fem.form(ufl.derivative(work, q, spin)))
        assert actual == pytest.approx(expected, abs=1.0e-9)
