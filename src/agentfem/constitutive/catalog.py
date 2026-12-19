# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Queryable maturity catalog for constitutive capabilities."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConstitutiveCapability:
    """What a material capability can truthfully do in this release."""

    name: str
    model: str
    maturity: str
    available_scope: str
    limitations: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "model": self.model,
            "maturity": self.maturity,
            "available_scope": self.available_scope,
            "limitations": self.limitations,
        }


_CAPABILITIES = {
    "barlat_lian": ConstitutiveCapability(
        name="barlat_lian",
        model="Barlat–Lian 1989 associated plane-stress sheet plasticity",
        maturity="experimental_fem_integrated",
        available_scope="constitutive.BarlatLianPlasticity, single points and operators.plastic_shell",
        limitations=(
            "flat reference with rolling along X by default, optional fixed 2D MaterialFrame",
            "exponent 6 or 8, monotone tabulated isotropic hardening, no transverse plastic shear",
            "no general 3D material or spatially varying frame",
        ),
    ),
    "saint_venant_kirchhoff": ConstitutiveCapability(
        name="saint_venant_kirchhoff",
        model="total-Lagrangian geometrically nonlinear isotropic elasticity",
        maturity="fem_integrated",
        available_scope="static 3D, 2D plane strain and exactly condensed plane stress; standard Newton increments and conservative serial arc-length",
        limitations=(
            "small material strains with finite rotations",
            "one material in convenience step",
            "no mixed incompressibility, initial stress, thermal strain, plasticity or automatic dynamics",
        ),
    ),
    "linear_elasticity": ConstitutiveCapability(
        name="linear_elasticity",
        model="isotropic and oriented 2D/3D anisotropic small-strain elasticity",
        maturity="fem_integrated",
        available_scope=(
            "static and implicit/explicit dynamics; constant right-handed material "
            "frames; 2D plane-stress orthotropy, general 2D reduced stiffness, and "
            "general or engineering-constant 3D anisotropy"
        ),
        limitations=(
            "spatially varying orientation fields are not yet lowered",
            "anisotropic thermoelastic expansion is not yet implemented",
            "laminate sections are currently section-level CLT assets, not shell elements",
        ),
    ),
    "fabric_surface": ConstitutiveCapability(
        name="fabric_surface",
        model=(
            "non-orthogonal warp/weft kinematics with independent tabulated yarn "
            "tension, trellising shear, and bending channels"
        ),
        maturity="experimental_fem_integrated",
        available_scope=(
            "finite-kinematics 2D in-plane membrane equilibrium for one surface or "
            "a named shared-kinematics multilayer stack through model.step; stable "
            "per-layer result fields; provider-neutral four-channel local fibrous-"
            "shell response and objective three-dimensional surface kinematics"
        ),
        limitations=(
            "the global membrane consumes tension and trellising shear but rejects bending",
            "fibrous-shell kinematics and constitutive blocks are local and are not yet a shell finite element",
            "tool contact, friction, inter-ply slip, locking, and forming controls are not implemented",
            "tabulated curves require user-owned experimental calibration",
        ),
    ),
    "neo_hookean": ConstitutiveCapability(
        name="neo_hookean",
        model="compressible finite-strain Neo-Hookean",
        maturity="fem_integrated",
        available_scope=(
            "nonlinear static in 3D and 2D plane strain; automatic or fixed "
            "load increments, Newton cutback/rollback, finite-J acceptance, "
            "and accepted-increment histories for ordinary Dirichlet and "
            "natural loading; affine periodic-cell load paths"
        ),
        limitations=(
            "one material contribution in the model convenience step",
            "2D plane stress thickness-stretch solve is not implemented",
        ),
    ),
    "j2_plasticity": ConstitutiveCapability(
        name="j2_plasticity",
        model="small-strain J2 plasticity with linear isotropic hardening",
        maturity="fem_integrated",
        available_scope=(
            "3D small-strain global Newton path with shared quadrature "
            "transaction, analytical consistent tangent, cyclic tabular "
            "amplitude, regional material dispatch, physical-increment "
            "cutback, work/energy history, structurally benchmarked "
            "distributed Newton, and portable full-Step restart across MPI "
            "rank counts"
        ),
        limitations=(
            "3D only; plane stress needs a constrained local return map",
            "combined hardening is reported separately at experimental maturity",
            "finite-strain J2 is a separate experimental strong-boundary and affine/MPC capability and is not implied by this maturity",
        ),
    ),
    "finite_strain_j2_plasticity": ConstitutiveCapability(
        name="finite_strain_j2_plasticity",
        model=(
            "multiplicative finite-strain J2 plasticity with quadratic Hencky "
            "elasticity and linear isotropic hardening"
        ),
        maturity="experimental_global_mpi_restart",
        available_scope=(
            "three-dimensional material-point paths with F=Fe Fp, associated "
            "isochoric flow, radial return in elastic logarithmic-strain space, "
            "typed Fp/PEEQ state, first-Piola/deformation-gradient discrete "
            "spectral analytical tangent with an independent centered-"
            "difference oracle, and two public model.step equilibrium "
            "providers sharing one rollback-safe quadrature transaction. The "
            "ordinary strong-boundary route supports compatible material "
            "regions, proportional prescribed motion, a shared normalized "
            "amplitude, and reference-configuration dead body/natural loads. "
            "The affine-periodic route uses exact serial affine reduction, "
            "distributed dolfinx_mpc Newton for displacement spaces, or an "
            "explicit PETSc T-transformation for mixed displacement-pressure "
            "spaces under prescribed macroscopic F. "
            "Both retain a collective quadrature-point equivalent-plastic-"
            "strain increment gate with rollback and cutback, accepted-state "
            "output, and portable checkpoint/restart across compatible MPI "
            "partitions"
        ),
        limitations=(
            "the ordinary route accepts only strong Dirichlet/remote-displacement constraints and reference dead loads; current/follower loads, absolute TimeDependentDirichlet histories, weak boundary models, contact, and MPC constraints require separate consistent lowering",
            "the affine route requires exactly one AbaqusPeriodicConstraint, prescribed macroscopic deformation, compatible regional materials sharing one state/tangent/energy contract, and no body or natural loads",
            "the production tangent is analytical for the declared spectral logarithmic-J2 update, while centered differentiation remains a selectable verification oracle; other finite-strain constitutive formulations require their own consistent linearization",
            "regional, strong-boundary, two-phase, serial/MPI, cutback, and portable restart tests pass; the independently reexecuted Lewandowski beam comparison passes curve, mesh, MPI, restart, and 45-to-90-to-180 increment gates without relaxing the fixed promotion contracts",
            "reaction output is available for strong constraints, but complete prescribed-motion work and plastic-dissipation energy closure are not yet claimed",
            "finite-strain kinematic hardening, plane stress, thermal coupling, damage, and deletion are not implemented",
        ),
    ),
    "chaboche_plasticity": ConstitutiveCapability(
        name="chaboche_plasticity",
        model=(
            "small-strain J2 plasticity with exponential isotropic and "
            "multi-component Armstrong-Frederick kinematic hardening"
        ),
        maturity="fem_integrated_experimental",
        available_scope=(
            "3D global Newton paths through the ordinary model.step interface; "
            "committed/trial PE, PEEQ and backstress quadrature state; "
            "backward-Euler local consistency; discrete algorithmic tangent; "
            "non-monotone tabular amplitudes; rollback, cutback, standard "
            "S/PE/PEEQ/ALPHA/MISES fields, and serial or portable restart"
        ),
        limitations=(
            "the published external source currently verifies model definition and parameters rather than a structure-level hysteresis curve",
            "plane stress, finite-strain Chaboche plasticity, and cyclic temperature coupling are not implemented",
            "complete Armstrong-Frederick recovery dissipation and cyclic energy closure remain a promotion gate",
        ),
    ),
    "thermoelasticity": ConstitutiveCapability(
        name="thermoelasticity",
        model="isotropic linear thermoelasticity",
        maturity="fem_integrated",
        available_scope=(
            "steady and implicit transient heat transfer with regional "
            "multi-material and tabulated conductivity/capacity; sequential "
            "thermal-stress and thermo-creep analysis with shared tabulated "
            "E, nu, alpha, k, and cp material assets"
        ),
        limitations=(
            "fully coupled monolithic temperature-displacement is not implemented",
            "thermal expansion tables are interpreted as secant coefficients relative to the declared reference temperature",
        ),
    ),
    "linear_viscoelasticity": ConstitutiveCapability(
        name="linear_viscoelasticity",
        model=(
            "standard-linear-solid and generalized-Maxwell/Prony small-strain "
            "relaxation spectra"
        ),
        maturity="fem_integrated_foundation",
        available_scope=(
            "relaxation modulus, storage/loss modulus, loss factor, WLF or "
            "Arrhenius time-temperature shift, exact linear-increment branch "
            "updates, atomic material-point state, and deterministic fitting "
            "for a user-declared relaxation-time spectrum; plus a 3D "
            "small-strain quasi-static global Step with exact quadrature state, "
            "incremental equilibrium, regional materials, serial/MPI solve, "
            "standard fields, constitutive energy evidence, temperature shift, "
            "uniform, declared nonuniform or adaptive error-controlled physical-time "
            "paths with atomic cutback, serial restart, and an "
            "independent Abaqus traction-controlled rod benchmark"
        ),
        limitations=(
            "the first global provider is three-dimensional, quasi-static, small-strain and uses strong constraints",
            "distributed portable restart remains a promotion gate",
            "nonlinear finite-strain viscoelasticity and physical-aging models are not implemented",
            "automatic relaxation-time selection and uncertainty quantification remain identification-layer work",
        ),
    ),
    "power_law_creep": ConstitutiveCapability(
        name="power_law_creep",
        model="isothermal and Arrhenius Mises time-hardening power-law creep",
        maturity="fem_integrated_foundation",
        available_scope=(
            "material-point constant-stress and relaxation checks plus a 3D "
            "small-strain global step with backward Euler, shared quadrature "
            "transaction, analytical tangent, automatic physical-time cutback, "
            "regional materials, shared E(T)/nu(T)/alpha(T) thermoelasticity, "
            "standard creep fields, mechanical work/energy histories, portable "
            "full-Step restart, MPI-portable quadrature state, and a scalar or "
            "finite-element or accepted-history temperature field for normalized "
            "Arrhenius rates and thermal strain"
        ),
        limitations=(
            "the 3D and axisymmetric global Newton routes retain an experimental MPI boundary",
            "coupled creep/plasticity requires an explicit composite material; K-R damage is not admitted",
            "external structural evidence is currently limited to the NAFEMS thick-cylinder benchmark",
            "no creep-damage regularization",
        ),
    ),
    "sinh_creep": ConstitutiveCapability(
        name="sinh_creep",
        model="isotropic hyperbolic-sine Mises creep",
        maturity="experimental_global_patch",
        available_scope=(
            "small-strain backward-Euler stress update with analytical consistent "
            "tangent, scalar/batch history parity, and the shared implicit creep "
            "Step; serial 3D held-stress and checkpoint/restart verification"
        ),
        limitations=(
            "global exponent must be >= 1; rate parameters are temperature independent",
            "shared thermoelastic properties do not imply temperature-dependent creep rate",
            "no independent structural or distributed validation for this law yet",
            "plasticity requires an explicit composite material; no contact, finite strain or damage evolution",
        ),
    ),
    "coupled_creep_plasticity": ConstitutiveCapability(
        name="coupled_creep_plasticity",
        model="simultaneous Mises creep and isotropic J2/Chaboche plasticity",
        maturity="experimental_global_patch",
        available_scope=(
            "same-increment local stress consistency and tangent; serial homogeneous "
            "3D physical-time Step with separate creep/plastic/backstress state, "
            "thermal expansion and Arrhenius power-law temperature history, "
            "joint cutback/restart and separated plastic energy channels"
        ),
        limitations=(
            "constant shared elastic moduli; no temperature-dependent plastic parameters or static recovery",
            "no MPI, regional composition, axisymmetry, contact or finite strain admission",
            "local point loop is a correctness foundation, not a new batch performance claim",
            "thermal input energy is excluded; mechanical ledger is not a full first-law balance",
            "independent uniaxial equations are verified; no independent multiaxial structural validation yet",
        ),
    ),
    "creep_damage": ConstitutiveCapability(
        name="creep_damage",
        model="Kachanov-Rabotnov damage coupling",
        maturity="material_point_verified",
        available_scope=(
            "exact constant-stress K-R strain/damage update, rupture-time "
            "screening and associative Mises tensor flow"
        ),
        limitations=(
            "von Mises is the only implemented multiaxial damage-stress measure",
            "no global quadrature creep step or mesh-regularized damage",
            "parameters require traceable material-specific calibration",
        ),
    ),
    "modified_theta_projection": ConstitutiveCapability(
        name="modified_theta_projection",
        model="three-parameter modified theta creep-curve projection",
        maturity="curve_projection_verified",
        available_scope=(
            "deterministic nonnegative curve fitting, strain/rate projection, "
            "and time-to-strain assessment"
        ),
        limitations=(
            "curve assessment only; not a global finite-element stress update",
            "stress and temperature dependence across tests must be calibrated externally",
        ),
    ),
    "stress_life_fatigue": ConstitutiveCapability(
        name="stress_life_fatigue",
        model="S-N/Basquin fatigue with rainflow and Miner damage",
        maturity="postprocessor",
        available_scope="scalar stress histories and block loading",
        limitations=(
            "uniaxial equivalent histories only",
            "no critical-plane multiaxial fatigue",
            "linear Goodman is the only mean-stress correction",
        ),
    ),
    "strain_life_fatigue": ConstitutiveCapability(
        name="strain_life_fatigue",
        model="combined Coffin-Manson-Basquin strain-life curve with rainflow and Miner sum",
        maturity="postprocessor",
        available_scope="signed scalar total mechanical strain histories within declared calibration bounds",
        limitations=(
            "no implicit tensor reduction, PEEQ substitution, or extrapolation",
            "uncorrected mean stress must be explicitly selected; no Morrow/SWT",
            "no stiffness damage, thermomechanical calibration or industrial lifetime certification",
        ),
    ),
    "creep_fatigue_assessment": ConstitutiveCapability(
        name="creep_fatigue_assessment",
        model="creep time-fraction plus declared fatigue interaction diagram",
        maturity="postprocessor",
        available_scope=(
            "source-identified dwell blocks, stress-life or scalar strain-life fatigue "
            "assessments, explicit piecewise-linear interaction curves, and "
            "structured SimulationResult attachment"
        ),
        limitations=(
            "does not embed ASME, R5, company, or material-specific allowable data",
            "does not replace cyclic plasticity, stress relaxation, or a coupled damage constitutive model",
            "rupture time and interaction curves require reviewed project sources",
        ),
    ),
    "cyclic_cohesive_fatigue": ConstitutiveCapability(
        name="cyclic_cohesive_fatigue",
        model=(
            "replaceable Mode-I opening-range or mixed-mode cohesive-energy "
            "fatigue damage layered on a bilinear envelope"
        ),
        maturity="experimental_mixed_mode_global_lifecycle",
        available_scope=(
            "independent cycle coordinate, sine/triangle/tabular force cycles, "
            "damage/front-limited cycle-jump decisions and ledger, analytical "
            "constant-extrema blocks, commit/rollback/restart, all-field "
            "physical-facet checkpoint, named 2D/3D cohesive interfaces, atomic "
            "multi-interface mesh splitting, global peak/valley/post-damage "
            "equilibrium lifecycle, automatic feedback cutback, durable cycle "
            "restart, native serial/MPI hyperelastic bulk-plus-cohesive Newton "
            "equilibrium with algorithmic tangent and strong-constraint reaction, "
            "3D failed-area/front/COD observations, complete local jump extrema, "
            "GI/GII cohesive-energy ranges, BK/power interaction, material-aware "
            "cyclic fields, ordered non-proportional jump paths, segment-resolved "
            "driving, and cross-rank-count physical-facet state portability"
        ),
        limitations=(
            "reference-point work and complete monotonic/fatigue energy closure remain",
            "peak/valley mixed-mode driving is limited to proportional cycles; non-proportional cycles require an explicitly ordered closed path",
            "reference fatigue evolution requires material/interface calibration",
            "local cohesive GI/GII drivers are not structural J-integral or VCCT energy-release rates",
            "no cylinder benchmark, cross-partition bulk restart, mixed-mode external validation, CT validation, or experimental prediction yet",
        ),
    ),
    "mixed_mode_cohesive_interface": ConstitutiveCapability(
        name="mixed_mode_cohesive_interface",
        model=(
            "quadratic nominal-traction initiation with bilinear energy "
            "evolution and BK or power-law mode interaction"
        ),
        maturity="experimental_global_facet_consumer",
        available_scope=(
            "2D/3D fixed paths, full vector jump and traction, intact/degraded "
            "tangential transfer, compression penalty, optional regularized "
            "Coulomb resistance, analytical tangent, standard interface fields, "
            "serial/MPI assembly, physical-facet restart, rigid-mode preflight, "
            "Mode-I deviation audit, spherical arc-length continuation, and an "
            "experimental proportional or ordered-path mixed-mode cyclic consumer"
        ),
        limitations=(
            "mixed-mode damage freezes mode mix at initiation and is intended for proportional or mildly changing paths",
            "friction is a smooth penalty regularization rather than a general contact active-set solver",
            "ordered non-proportional cycles are supported on fixed paths; free-path crack growth is not implemented",
            "no external mixed-mode structural benchmark has yet promoted this experimental law",
        ),
    ),
    "abaqus_user_material_bridge": ConstitutiveCapability(
        name="abaqus_user_material_bridge",
        model="solver-neutral material-point protocol and UMAT/UHYPER adapter specification",
        maturity="interface_contract",
        available_scope="validated data contracts and migration architecture",
        limitations=(
            "no compiled Abaqus subroutine adapter",
            "no quadrature-field state driver",
            "arbitrary UMAT/UHYPER source is not executable",
        ),
    ),
}


def capabilities() -> tuple[ConstitutiveCapability, ...]:
    """Return all constitutive capabilities in stable name order."""

    return tuple(_CAPABILITIES[name] for name in sorted(_CAPABILITIES))


def capability(name: str) -> ConstitutiveCapability:
    """Return one capability or raise with the available names."""

    key = str(name).lower().replace("-", "_")
    try:
        return _CAPABILITIES[key]
    except KeyError as exc:
        raise KeyError(
            f"Unknown constitutive capability {name!r}; "
            f"available={tuple(sorted(_CAPABILITIES))}."
        ) from exc
