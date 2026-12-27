# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Research-only finite-strain energy on live FP64 tensors.

This does not register a learned material, provide a stable-step envelope or
extend the released small-strain provider contract. Torch and mechanics are
loaded only by a caller explicitly constructing this experiment.
"""

from collections import OrderedDict
from dataclasses import dataclass
from math import isfinite

from ..dependencies import require


@dataclass(frozen=True)
class EnergyResponse:
    """Per-reference-volume energy, PK1, optional dP/dF[H], point mask."""

    energy: object
    first_piola: object
    tangent_action: object | None
    valid: object

    @property
    def ok(self):
        """Device scalar. A false value rejects the entire batch."""
        return self.valid.all()

    def checked(self):
        """Explicit synchronization for an observation or optimizer boundary."""
        if not bool(self.ok):
            raise ValueError("Rejected finite-strain energy batch. Check stretches, J and finite data.")
        return self


class _InvariantEnergy:
    """Shared domain checks, invariants, physical matrix and derivatives."""

    def __init__(self, matrix):
        self.torch = require("torch", extra="ml", capability="Device energy research")
        from ..constitutive import _resident_finite
        from ..constitutive.hyperelasticity import MooneyRivlinProperties

        if type(matrix) is not MooneyRivlinProperties or matrix.plane_stress_incompressible:
            raise TypeError("Expected three-dimensional compressible Mooney-Rivlin properties.")
        self.c10, self.c01 = float(matrix.c10), float(matrix.c01)
        self.bulk = float(matrix.bulk_modulus)
        if not all(map(isfinite, (self.c10, self.c01, self.bulk))):
            raise ValueError("Expected finite energy coefficients.")
        self._finite = _resident_finite

    def _tensor(self, value, name, trailing):
        t = self.torch
        if (type(value) not in (t.Tensor, t.nn.Parameter) or value.layout != t.strided
                or value.dtype != t.float64 or value.device.type not in ("cpu", "cuda")
                or value.ndim != 1 + len(trailing) or not value.shape[0]
                or value.shape[1:] != trailing or value.is_inference()):
            axes = ", ".join(("n", *map(str, trailing))) if trailing else "n,"
            raise ValueError(f"Expected nonempty strided FP64 {name} with shape ({axes}).")
        if hasattr(self, "_eye") and value.device != self._eye.device:
            raise ValueError("All tensors must be on the bound device.")

    def _energy(self, gradient):
        t, finite = self.torch, self._finite
        _, h, _, j, valid = finite._geometry(t, self._eye, gradient)
        h = t.where(valid[:, None, None], h, 0.)
        # H = J^(-2/3) C - I. Since det(I+H)=1, tr(H) equals
        # -tr(cof H)-det H. Both isochoric features retain the quadratic
        # limit, even for shear so small that direct subtraction loses it.
        scale = j.pow(-2./3.)[:, None, None]
        h = scale*h + (scale-1.)*self._eye
        cof = finite._cofactor(t, h)
        tail = finite._det(h, cof)
        i1 = -finite._trace(cof) - tail
        i2 = i1 - tail
        volume = (j-1.)**2
        base = self.c10*i1 + self.c01*i2 + .5*self.bulk*volume
        features = t.stack((i1, i2, volume), dim=1)
        correction, good = self._correction(features)
        return base + (2.*(self.c10+self.c01))*correction, valid & good

    def evaluate(self, gradient, direction=None, *, differentiable=True):
        """Compute dW/dF and, if requested, its action on a direction.

        Supply the total deformation gradient and an optional equally
        shaped perturbation, both (points, 3, 3). No conversion, staging,
        host decision on data, or mutation of caller gradient flags. A
        differentiable response retains gradients through upstream element
        kinematics, network weights and the tangent action. Invalid entries
        are marked on the device and must not be accepted by a solver.
        """
        t = self.torch
        if type(differentiable) is not bool or t.is_inference_mode_enabled():
            raise ValueError("Expected a boolean differentiable flag and autograd-capable execution.")
        self._check_weights()
        self._tensor(gradient, "deformation gradient", (3, 3))
        if direction is not None:
            self._tensor(direction, "tangent direction", (3, 3))
            if direction.shape != gradient.shape:
                raise ValueError("A tangent direction must match the deformation batch.")
        with t.enable_grad():
            # If upstream kinematics are already tracked, use the exact
            # tensor to preserve the global graph. Otherwise share storage.
            f = gradient if gradient.requires_grad else gradient.detach().requires_grad_(True)
            energy, valid = self._energy(f)
            stress, = t.autograd.grad(energy.sum(), f, create_graph=differentiable or direction is not None)
            valid = valid & t.isfinite(energy) & t.isfinite(stress).all(dim=(1, 2))
            action = None
            if direction is not None:
                clean = t.isfinite(direction)
                # The Hessian is self-adjoint. Use a VJP without constructing
                # any 9 x 9 block or differentiating the supplied direction.
                action, = t.autograd.grad(stress, f, grad_outputs=t.where(clean, direction, 0.),
                                          create_graph=differentiable)
                valid = valid & clean.all(dim=(1, 2)) & t.isfinite(action).all(dim=(1, 2))
                action = t.where(valid[:, None, None], action, float("nan"))
            energy = t.where(valid, energy, float("nan"))
            stress = t.where(valid[:, None, None], stress, float("nan"))
        if not differentiable:
            energy, stress = energy.detach(), stress.detach()
            if action is not None:
                action = action.detach()
        return EnergyResponse(energy, stress, action, valid)


class DeviceEnergy(_InvariantEnergy):
    """Isotropic Mooney-Rivlin base plus a stress-free invariant network.

    weights is a live (units, 4) FP64 tensor. Each row gives three input
    weights and an output amplitude. Squared tanh constrains each coefficient
    to [0, 1]. log(cosh) has zero value and slope at zero, so the network
    preserves the reference stress and infinitesimal elastic moduli. The
    caller owns this tensor, its optimizer, and all constitutive inputs.
    """

    def __init__(self, matrix, weights):
        super().__init__(matrix)
        self.weights = weights
        self._check_weights()
        self._eye = self.torch.eye(3, dtype=weights.dtype, device=weights.device)

    def _check_weights(self):
        self._tensor(self.weights, "network weights", (4,))

    def _correction(self, features):
        t = self.torch
        good = t.isfinite(self.weights)
        coefficients = t.where(good, self.weights, 0.).tanh().square()
        activation = features @ coefficients[:, :3].T
        # Stable log(cosh(x)) near the origin. Both the stretch range and
        # bounded network coefficients keep sinh in its finite FP64 range.
        hidden = t.log1p(2. * t.sinh(.5*activation).square())
        return hidden @ coefficients[:, 3], good.all()


def _mlp_layout(t, module):
    """Read only an exact Sequential layout. Never call the supplied model."""
    def attributes(node):
        data = vars(node)
        if ("forward" in data or data["_buffers"]
                or any(data.get(name) for name in ("_forward_hooks", "_forward_pre_hooks",
                                                   "_backward_hooks", "_backward_pre_hooks"))):
            raise ValueError("Expected plain modules without hooks, buffers or overrides.")
        return data

    if type(module) is not t.nn.Sequential:
        raise TypeError("Expected a plain torch.nn.Sequential.")
    root = attributes(module)
    layers = root["_modules"]
    if (len(layers) < 3 or len(layers) % 2 == 0 or root["_parameters"]):
        raise ValueError("Expected alternating Linear/Tanh layers ending in a scalar Linear.")
    layout = {}
    width = 3
    for index, (name, layer) in enumerate(layers.items()):
        expected = t.nn.Tanh if index % 2 else t.nn.Linear
        if type(layer) is not expected or type(name) is not str:
            raise TypeError("Only alternating plain Linear/Tanh layers are accepted.")
        data = attributes(layer)
        parameters = data["_parameters"]
        if data["_modules"] or (index % 2 and parameters):
            raise ValueError("Unexpected nested layers or parameters.")
        if index % 2:
            continue
        out = data["out_features"]
        if data["in_features"] != width or out <= 0 or set(parameters) != {"weight", "bias"}:
            raise ValueError("Expected a connected three-input pointwise network.")
        for key, shape in (("weight", (out, width)), ("bias", (out,))):
            value = parameters[key]
            if (type(value) is not t.nn.Parameter or value.dtype != t.float64 or value.shape != shape):
                raise ValueError("Expected FP64 Linear layers with bias.")
            layout[f"{name}.{key}"] = shape
        width = out
    if width != 1:
        raise ValueError("Expected a scalar network output.")
    return layout


class PointwiseMLPEnergy(_InvariantEnergy):
    """Borrow an in-memory FP64 Linear/Tanh MLP's leaf tensors by name.

    The module describes the topology only. Its forward method, state
    serialization and hooks never participate in constitutive evaluation.
    A scalar network g adds mu * ||x||² g(x)² to the invariant energy.
    Pass module.state_dict(keep_vars=True) for live parameter gradients.
    """

    def __init__(self, matrix, module, state_dict):
        super().__init__(matrix)
        layout = _mlp_layout(self.torch, module)
        if (type(state_dict) not in (dict, OrderedDict)
                or any(type(key) is not str for key in state_dict)
                or set(state_dict) != set(layout)):
            raise ValueError("Expected an in-memory state_dict with exactly the module's keys.")
        self._layout = layout
        self.weights = tuple(state_dict[key] for key in layout)
        self._check_weights()
        self._eye = self.torch.eye(3, dtype=self.torch.float64, device=self.weights[0].device)

    def _check_weights(self):
        for (key, shape), value in zip(self._layout.items(), self.weights, strict=True):
            self._tensor(value, key, shape[1:])
            if (value.shape != shape or not value.is_leaf or value.device != self.weights[0].device
                    or value._backward_hooks or getattr(value, "_post_accumulate_grad_hooks", None)):
                raise ValueError("Expected matching hook-free FP64 leaf tensors on one device.")

    def _correction(self, features):
        t = self.torch
        output, good = features, True
        for i in range(0, len(self.weights), 2):
            w, b = self.weights[i:i+2]
            finite = t.isfinite(w).all() & t.isfinite(b).all()
            z = output @ t.where(finite, w, 0.).T + t.where(finite, b, 0.)
            # Catch an overflowing preactivation before tanh can hide it.
            valid = finite & t.isfinite(z).all(dim=1)
            good = good & valid
            z = t.where(valid[:, None], z, 0.)
            output = z if i+2 == len(self.weights) else z.tanh()
        return features.square().sum(dim=1) * output[:, 0].square(), good
