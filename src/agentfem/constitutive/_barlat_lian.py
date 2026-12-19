# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Associated Barlat–Lian (1989), doi:10.1016/0749-6419(89)90019-3."""

from math import comb, sqrt
from dataclasses import dataclass
import numpy as np

from ._sheet_history import SheetHistory
from .user_material import _real_material_array, _real_material_scalar


def _normal(stress, a, h, p, m):
    """q and tensor normal for [M11,M22,M12]. Polynomial also at double roots."""
    x, y, t = stress
    k, d = (x + h * y) / 2, (x - h * y) / 2
    j = d * d + (p * t) ** 2
    value, dk, dj = 0.0, 0.0, 0.0
    for i in range(m // 2 + 1):
        n = m - 2 * i
        b = a * comb(m, 2 * i) if n else a + (2 - a) * 2 ** (m - 1)
        value += b * k**n * j**i
        if n:
            dk += n * b * k ** (n - 1) * j**i
        if i:
            dj += i * b * k**n * j ** (i - 1)
    if value == 0:
        return 0.0, np.zeros(3)
    q = value ** (1 / m)
    return q, q / (m * value) * np.array([dk / 2 + d * dj, h * (dk / 2 - d * dj), p * p * t * dj])


@dataclass(frozen=True)
class SheetPointResponse:
    """Completed deformation gradient, first Piola stress, dP[:,:2]/dF[:,:2] and trial history."""

    deformation_gradient: np.ndarray
    first_piola: np.ndarray
    tangent: np.ndarray
    state_new: np.ndarray


class BarlatLianPlasticity(SheetHistory):
    """Plane-stress sheet in rolling (X) and transverse (Y) axes.

    Supply tensile plastic width/thickness ratios at 0, 45 and 90 degrees
    and the rolling-direction true yield stress versus equivalent plastic
    strain. Choose exponent 6 or 8 explicitly. The table holds its last
    stress beyond the final point. Use with operators.plastic_shell on flat
    references or call plane_stress directly. No 3D yield surface is implied.
    """

    name = "Barlat-Lian 1989 logarithmic sheet"

    def __init__(self, *, young, poisson, r0, r45, r90, exponent, plastic_strain, yield_stress):
        from scipy.optimize import brentq

        raw = (r0, r45, r90)
        if any(isinstance(v, (bool, np.bool_)) for v in raw):
            raise ValueError("Expected numeric Lankford ratios.")
        self._ratios = tuple(_real_material_scalar(v, label="Lankford ratio") for v in raw)
        r0, r45, r90 = self._ratios
        if min(self._ratios) <= 0:
            raise ValueError("Expected positive Lankford ratios r0, r45 and r90.")
        exponent = _real_material_scalar(exponent, label="exponent")
        if exponent not in (6, 8):
            raise ValueError("Barlat-Lian requires exponent 6 or 8.")
        exponent = int(exponent)
        self._init_table(
            _real_material_scalar(young, label="Young's modulus"),
            _real_material_scalar(poisson, label="Poisson ratio"),
            _real_material_array(plastic_strain, label="plastic strain"),
            _real_material_array(yield_stress, label="yield stress"),
            "agentfem.barlat_lian_1989",
        )
        a = 2 - 2 * sqrt((r0 / (1 + r0)) * (r90 / (1 + r90)))
        h = sqrt((r0 / (1 + r0)) / (r90 / (1 + r90)))
        if not (0 < a < 2 and np.isfinite(h) and h > 0):
            raise ValueError("Unrepresentable Barlat-Lian coefficients.")

        def residual(p):
            # Width strain at 45 degrees is (N11+N22)/2-N12;
            # plastic incompressibility gives thickness strain -(N11+N22).
            _, (x, y, t) = _normal((0.5, 0.5, 0.5), a, h, p, exponent)
            return t - (r45 + 0.5) * (x + y)

        upper = 1.0
        while upper < 1.0e6 and residual(upper) < 0:
            upper *= 2
        if residual(upper) < 0:
            raise ValueError("Cannot bracket the shear coefficient from the given Lankford ratios.")
        p = brentq(residual, 0.0, upper, xtol=1.0e-14)
        if not np.isfinite(p) or p <= 0:
            raise ValueError("Unrepresentable Barlat-Lian shear coefficient.")
        self._coefficients = a, h, p, exponent

    def as_dict(self):
        a, h, p, m = self._coefficients
        return dict(
            model="barlat-lian-plane-stress.v1",
            young=float(self.young),
            poisson=float(self.poisson),
            lankford=list(self._ratios),
            a=a,
            h=h,
            p=p,
            exponent=m,
            plastic_strain=self._ep.tolist(),
            yield_stress=self._sy.tolist(),
        )

    def equivalent_stress(self, stress):
        """Equivalent stress of a symmetric 2×2 plane stress tensor in material axes."""
        s = _real_material_array(stress, label="plane stress")
        if s.shape != (2, 2) or not np.isfinite(s).all():
            raise ValueError("Expected a finite symmetric 2x2 stress.")
        scale = abs(s).max()
        if not scale:
            return 0.0
        # A basis rotation can round the two shear entries differently.
        # Bound that discrepancy in units of the largest tensor component.
        s = s / scale
        if abs(s[0, 1] - s[1, 0]) > 16 * np.finfo(float).eps:
            raise ValueError("Expected a finite symmetric 2x2 stress.")
        shear = 0.5 * (s[0, 1] + s[1, 0])
        return float(scale * _normal((s[0, 0], s[1, 1], shear), *self._coefficients)[0])

    def plane_stress(self, tangents, *, state_old=None):
        """Trial from two 3D tangent columns (3×2), row-major 6×6 tangent.

        Pass a previous response's state_new explicitly to advance the path.
        Omitting state_old starts a virgin material point.
        """
        t = _real_material_array(tangents, label="sheet tangents")
        z = (
            self.state_schema.initial_state()
            if state_old is None
            else _real_material_array(state_old, label="sheet history")
        )
        if t.shape != (3, 2) or not np.isfinite(t).all() or z.shape != (10,):
            raise ValueError("Expected finite 3x2 tangents and ten sheet history values.")
        f = np.column_stack((t, np.cross(t[:, 0], t[:, 1])))
        F, P, A, Z = self._integrate(f[None], np.ascontiguousarray(z[None]))
        return SheetPointResponse(
            F[0], np.column_stack((P[0].reshape(3, 2), np.zeros(3))), A[0], Z[0]
        )

    def _update_sheet_batch(self, request, tolerance):
        if request.state_schema != self.state_schema:
            raise ValueError("Expected Barlat-Lian sheet history.")
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Expected a positive surface tolerance.")
        return self._integrate(request.deformation_gradient_new, request.state_old)

    def _integrate(self, gradients, history):
        f = gradients.copy(order="C")
        if not np.isfinite(f).all():
            raise ValueError("Nonfinite sheet gradient.")
        if not np.isfinite(history).all():
            raise ValueError("Nonfinite sheet history.")
        out = np.zeros((len(f), 53))
        try:
            from agentfem._hill_surface import barlat
        except ImportError:
            barlat = None
        if barlat is not None:
            barlat(
                f, history, self._ep, self._sy, out, self.young, self.poisson, *self._coefficients
            )
        for i in np.flatnonzero(~(out[:, 52] > 0)):
            from ._barlat_reference import plane_return

            out[i] = plane_return(self, f[i, :, :2], history[i])
        f[:, :, 2] = np.cross(f[:, :, 0], f[:, :, 1]) * out[:, 52, None]
        return f, out[:, :6], out[:, 6:42].reshape(-1, 6, 6), out[:, 42:52]
