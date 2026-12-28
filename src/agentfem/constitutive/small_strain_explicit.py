# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Rate-independent small-strain providers with an explicit elastic envelope."""

from dataclasses import dataclass
import numpy as np
from .small_strain_user_material import (
    SmallStrainUserMaterial,
    validated_small_strain_batch_update,
    MaterialParameterSchema,
    SmallStrainMaterialPointOutput,
    small_strain_tangent_convention,
)
from .user_material import MaterialStateSchema, MaterialStateVariable
from .plasticity import _J2IsotropicHardening, J2PlasticState


@dataclass(frozen=True)
class SmallStrainExplicitMaterial:
    """Provider plus density and an upper elastic tangent for stable time steps.

    Envelope uses engineering strain, xx yy zz xy yz xz. Only rate-independent
    providers with stored-energy and dissipation reporting are admitted. Each
    evaluated tangent is checked against this envelope; it is not a guarantee
    for arbitrary unseen branches of a user material.
    """

    provider: object
    elastic_envelope: np.ndarray
    density: float
    parameters: object = None

    def __post_init__(self):
        if not isinstance(self.provider, SmallStrainUserMaterial):
            raise TypeError("A SmallStrainUserMaterial provider is required.")
        if not callable(getattr(self.provider, "summary", None)):
            raise TypeError(
                "Explicit provider must expose a stable summary for checkpoints."
            )
        if getattr(self.provider, "rate_independent", False) is not True:
            raise NotImplementedError(
                "Explicit small-strain bridge currently requires rate independence."
            )
        C = np.array(self.elastic_envelope, dtype=float, copy=True)
        if (
            C.shape != (6, 6)
            or not np.isfinite(C).all()
            or not np.allclose(C, C.T, rtol=1e-12, atol=0)
        ):
            raise ValueError("Elastic envelope must be finite symmetric 6x6.")
        np.linalg.cholesky(C)
        if not np.isfinite(self.density) or self.density <= 0:
            raise ValueError("Positive finite density required.")
        C.setflags(write=False)
        object.__setattr__(self, "elastic_envelope", C)
        object.__setattr__(
            self,
            "parameters",
            self.provider.parameter_schema.validate(
                getattr(self.provider, "parameters", {})
                if self.parameters is None
                else self.parameters
            ),
        )

    def _trial(self, request, workspace):
        """Check a local trial without committing history or owning device state."""
        response = _explicit_j2_trial(self, request, workspace)
        if response is not None:
            return response
        r = validated_small_strain_batch_update(self.provider, request)
        if r.stored_energy_density is None or r.dissipation_density_increment is None:
            raise ValueError(
                "Explicit material must report stored energy and dissipation."
            )
        if r.minimum_suggested_time_scale < 1:
            raise ValueError(
                "Material requests a smaller increment; fixed explicit step rejected."
            )
        C = r.consistent_tangent.copy()
        if r.tangent_convention.shear_convention == "tensor":
            C[:, :, 3:] *= 0.5
        # Congruence keeps strain units balanced and tests the envelope relatively.
        inv = np.linalg.inv(np.linalg.cholesky(self.elastic_envelope))
        scaled = np.einsum("ij,qjk,lk->qil", inv, C, inv)
        if not np.allclose(scaled, scaled.transpose(0, 2, 1), rtol=0, atol=1e-10):
            raise ValueError("Material engineering tangent must be symmetric.")
        eig = np.linalg.eigvalsh(scaled)
        if eig.min() < -1e-9 or eig.max() > 1 + 1e-9:
            raise ValueError(
                "Material tangent violates positive elastic stability envelope."
            )
        return (r.cauchy_stress.copy(), r.state_new.copy(),
                r.stored_energy_density.copy(), r.dissipation_density_increment)

    @property
    def name(self):
        return self.provider.name

    def summary(self):
        return dict(
            kind="small_strain_explicit_material",
            name=self.name,
            parameters=dict(self.parameters),
            density=float(self.density),
            elastic_envelope=self.elastic_envelope.tolist(),
            provider=self.provider.summary(),
            state_schema=self.provider.state_schema.summary(),
        )


_ENGINEERING_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))


def _engineering_tangent(tensor):
    return np.array([[tensor[i, j, k, l] for k, l in _ENGINEERING_PAIRS] for i, j in _ENGINEERING_PAIRS])


class _J2Provider:
    rate_independent = True
    parameter_schema = MaterialParameterSchema("agentfem.native_j2.parameters")
    tangent_convention = small_strain_tangent_convention(shear_convention="engineering")
    state_schema = MaterialStateSchema(
        "agentfem.native_j2.state",
        (
            MaterialStateVariable("plastic_strain", shape=(3, 3), output_name="PE"),
            MaterialStateVariable("equivalent_plastic_strain", output_name="PEEQ"),
        ),
    )

    def __init__(self, material):
        self.material = material
        self.name = material.name

    def summary(self):
        return self.material.as_dict()

    def update(self, point):
        old = J2PlasticState(point.state_old[:9].reshape(3, 3), point.state_old[9])
        r = self.material.update(point.strain_new, old)
        C = _engineering_tangent(r.algorithmic_tangent)
        elastic = point.strain_new - r.state.plastic_strain
        stored = (
            0.5 * np.sum(elastic * r.stress)
            + self.material._hardening_storage(r.state.equivalent_plastic_strain)
        )
        return SmallStrainMaterialPointOutput(
            r.stress,
            C,
            np.r_[r.state.plastic_strain.ravel(), r.state.equivalent_plastic_strain],
            self.state_schema,
            self.tangent_convention,
            stored_energy_density=float(stored),
            dissipation_density_increment=r.energy_increment.discrete_dissipation,
        )


_NATIVE_UPDATE = _J2Provider.update


def explicit_small_strain_j2(material, *, density):
    """Adapt the existing radial-return J2 model without duplicating its law."""
    if not isinstance(material, _J2IsotropicHardening):
        raise TypeError("Expected an isotropic-hardening J2 material.")
    C = _engineering_tangent(material.elastic_tangent())
    return SmallStrainExplicitMaterial(_J2Provider(material), C, density)


def _check_isotropic_envelope(factors, law):
    """Eigenvalues of the actual elastic-normalized tangent, without a 6x6 field.

    In orthonormal tensor coordinates only the volume and radial modes
    couple. Retain the computed trace of n even when roundoff makes it
    nonzero. The four remaining deviatoric modes have ratio a/(2G).
    """
    n = factors[:, :6]
    a, b = factors[:, 6], factors[:, 7]
    twice_g = 2 * law.shear_modulus
    trace = n[:, :3].sum(axis=1)
    normal = n[:, :3] - trace[:, None] / 3
    dev2 = (normal**2).sum(axis=1) + 2 * (n[:, 3:]**2).sum(axis=1)
    x = trace / (3 * np.sqrt(law.bulk_modulus))
    y = np.sqrt(dev2 / twice_g)
    ratio = a / twice_g
    d0, d1 = 1 - b * x * x, ratio - b * y * y
    radius = np.hypot(d0 - d1, 2 * b * x * y)
    low, high = (d0 + d1 - radius) / 2, (d0 + d1 + radius) / 2
    if not ((low >= -1e-9) & (high <= 1 + 1e-9)
            & (ratio >= -1e-9) & (ratio <= 1 + 1e-9)).all():
        raise ValueError("Material tangent violates positive elastic stability envelope.")


def _builtin_j2_law(material):
    """Admit only the original provider, convention, update and envelope."""
    from ._j2_batch import supports_batch

    provider = material.provider
    if type(provider) is not _J2Provider:
        return None
    law = provider.material
    if (getattr(provider.update, "__func__", None) is not _NATIVE_UPDATE
            or getattr(provider.update, "__self__", None) is not provider
            or hasattr(provider, "update_batch")
            or provider.state_schema is not _J2Provider.state_schema
            or provider.tangent_convention is not _J2Provider.tangent_convention
            or not supports_batch(law)
            or not np.array_equal(material.elastic_envelope, _engineering_tangent(law.elastic_tangent()))):
        return None
    return law


def _explicit_j2_trial(material, request, workspace):
    """Return a private response for the unmodified built-in law, else defer."""
    from ._j2_batch import _tabulated_strength, execution_device, integrate

    if type(material.provider) is not _J2Provider:
        return None
    device = execution_device()
    law = _builtin_j2_law(material)
    old = request.state_old
    pe, p = old[:, :9].reshape(-1, 3, 3), old[:, 9]
    if law is None or not np.array_equal(pe, pe.swapaxes(1, 2)):
        if device != "cpu":
            raise ValueError("Explicit CUDA J2 requires an unmodified built-in law and envelope.")
        return None

    strain = request.strain_new
    stress, factors, plastic, equivalent, _ = integrate(
        law, strain, pe, p, device=device, factored=True, workspace=workspace,
    )
    _check_isotropic_envelope(factors, law)
    state = np.empty_like(old)
    state[:, :9] = plastic.reshape(-1, 9)
    state[:, 9] = equivalent
    hardening = law._hardening_storage(equivalent)
    stored = 0.5 * np.sum((strain - plastic) * stress, axis=(1, 2)) + hardening
    # Same backward-Euler energy split as the scalar material. Use the
    # difference of the two stored history values (including at table knots).
    if hasattr(law, "isotropic_hardening"):
        _, strength = _tabulated_strength(np, *law.isotropic_hardening._segments(), equivalent)
    else:
        strength = law.yield_stress + law.hardening_modulus * equivalent
    dp = equivalent - p
    backward = (strength - law.yield_stress) * dp - (hardening - law._hardening_storage(p))
    dissipated = law.yield_stress * dp + backward
    if not (np.isfinite(stored).all() and np.isfinite(dissipated).all()):
        raise ValueError("Nonfinite explicit J2 energy.")
    return stress, state, stored, dissipated
