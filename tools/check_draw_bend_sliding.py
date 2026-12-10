"""Check the frozen die shear update against adjacent accepted coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_draw_bend_contact import read


def check(root):
    mapping = previous = None
    count = sliding = opening = 0
    arc_count = arc_sliding = 0
    error = 0.0
    paths = sorted(root.glob("stroke-*"), key=lambda p: float(p.name[7:]))
    for path in paths:
        _, mapping, current = read(path, mapping, previous)
        if previous is not None:
            s, x, z, tau = current
            last, x0, z0, old_tau = previous
            if not np.isclose(s - last, 0.125):
                raise ValueError("Expected adjacent accepted 0.125 mm increments.")
            # Unit outward normal of the tangent flats and quarter circle.
            a, b = 31 - x, z + 5.39
            radius = np.hypot(a.clip(0), b.clip(0))
            nx = np.divide(
                -a.clip(0), radius, out=-(a >= b).astype(float), where=radius > 0
            )
            nz = np.divide(
                b.clip(0), radius, out=(b > a).astype(float), where=radius > 0
            )
            gap = radius + np.minimum(np.maximum(a, b), 0) - 5
            arg = (1 - gap / 0.39).clip(0)
            cap = 0.144 * 5 * arg * np.expm1(arg) / np.expm1(1)
            trial = old_tau + 20 * ((x - x0) * nz - (z - z0) * nx)
            pred = np.clip(trial, -cap, cap)
            error = max(error, float(np.max(abs(pred - tau))))
            np.testing.assert_allclose(pred, tau, rtol=1e-8, atol=1e-7)
            slipping = (cap > 1e-8) & (abs(trial) > cap + 1e-8)
            sliding += int(np.count_nonzero(slipping))
            arc = (a > 0) & (b > 0) & (cap > 1e-8)
            arc_count += int(arc.sum())
            arc_sliding += int(np.count_nonzero(arc & slipping))
            opening += int(np.count_nonzero((cap == 0) & (abs(old_tau) > 1e-8)))
            count += tau.size
        previous = current
    if not count or not sliding:
        raise ValueError("No usable sliding increments.")
    return dict(
        samples=count,
        sliding=sliding,
        released_shear=opening,
        peak_error_MPa=error,
        active_arc_samples=arc_count,
        sliding_arc_samples=arc_sliding,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(check(parser.parse_args().root)))
