# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""The explicit Hill section uses the same local return as the full tangent."""
import numpy as np
import pytest

native = pytest.importorskip("agentfem._hill_surface")


def _section(layers):
    z, w = np.polynomial.legendre.leggauss(layers)
    g = np.zeros((5, 12))
    g[:, [0, 3]] = 1.
    old = np.zeros((len(g), layers, 10))
    old[:, :, [0, 4, 8]] = 1.
    ep = np.array([0., .005, .04])
    sy = np.array([167., 185., 230.])
    return g, old, ep, sy, .15*z + .015, .15*w


def _outputs(old):
    return (np.empty((*old.shape[:2], 3, 3)), np.empty_like(old), np.empty((len(old), 12)))


a, b, c, xy = 1 / np.square([1., 1.0402, 1.24897, 1.07895])
LAW = (206000., .3, a, b, (c-a-b)/2, 3*xy)


def _compare(args, expected, law=LAW):
    old = args[1]
    saved = old.copy()
    full, force_only = _outputs(old), _outputs(old)
    tangent = np.empty((len(old), 12, 12))
    mask = native._section_mask(*args, *full, tangent, *law)
    assert mask == bytes(expected)
    assert native._section_force_mask(*args, *force_only, *law) == mask
    valid = np.frombuffer(mask, dtype=np.bool_)
    for actual, reference in zip(force_only, full, strict=True):
        # Partly written rows of rejected sections must never be consumed.
        assert actual[valid].tobytes() == reference[valid].tobytes()
    assert old.tobytes() == saved.tobytes()
    return force_only[1]


@pytest.mark.parametrize("layers", [3, 7])
def test_force_kernel_matches_elastic_plastic_unload_and_reverse(layers):
    args = _section(layers)
    g, old = args[:2]
    g[:, 4] = np.linspace(-.01, .01, len(g))
    for scale in (0., 1., .97, .35, -.1):
        # Include difficult small elastic stretches late in the Newton return.
        strain = scale*np.array([.0001, .003, .01134, .01753, .01823])
        g[:, 0], g[:, 3] = 1. + strain, 1. - .2*strain
        g[:2, 1] = .3*strain[:2]
        g[:2, 6] = 2.*strain[:2]
        state = _compare(args, [1]*len(g))
        assert np.all(state[..., 9] >= old[..., 9])
        old[:] = state
    assert old[0, :, 9].max() == 0.
    assert old[-1, :, 9].min() > .005


def test_force_kernel_rejects_whole_sections_and_preserves_neighbours():
    args = _section(5)
    g, old = args[:2]
    g[:, 0] += .004
    old[1, -1, 5] = .001  # Last layer needs the general 3-D return.
    g[2] = 0.             # Singular surface metric.
    g[3, 0] = 1.06        # Beyond the condensed plastic increment limit.
    _compare(args, [1, 0, 0, 0, 1])
    g[1:4] = g[0]
    old[1, -1, 5] = 0.
    _compare(args, [1]*len(g))


def test_force_kernel_preserves_rejection_of_overflowing_derivative():
    # Zero stress at the identity does not imply a representable tangent.
    args = _section(3)
    _compare(args, [1]*len(args[0]), (1.e307, .45, *LAW[2:]))
    _compare(args, [0]*len(args[0]), (1.5e308, .45, *LAW[2:]))


def test_force_kernel_checks_buffers_before_writing():
    args = _section(3)
    f, state, force = _outputs(args[1])
    f.fill(7.)
    with pytest.raises(ValueError, match="buffer lengths"):
        native._section_force_mask(*args, f, state, force[:-1], *LAW)
    state.flags.writeable = False
    with pytest.raises((ValueError, BufferError)):
        native._section_force_mask(*args, f, state, force, *LAW)
    assert np.all(f == 7.)
