# Pressure-dependent plasticity and ductile damage

These experimental Cartesian 3D laws use the existing small-strain material
contract. For quasi-static solids select `studies.static_solid(dimension=3,
nonlinear=True)`, register **one** law with `model.material(law)`, and use
`model.step(target=u, ...)`. The standard procedure owns equilibrium,
accepted states, history and output. The examples below use MPa. The
`stress_unit` label records units; it does not convert numbers. Input and
output strains use tensor shear, ordered xx, yy, zz, xy, yz, xz in flat
state arrays. Stress is positive in tension. An explicit model unit system
must agree with the material's stress label before assembly. Pa matches
SI and N/m^2; MPa matches N/mm^2 and the tonne-mm-s system. Use exactly
matching labels for unrecognized stress units.

## Associated Drucker–Prager

```python
from agentfem import constitutive as c

law = c.AssociatedDruckerPrager(
    young=20000., poisson=.25, pressure_slope=.18, mises_factor=.9,
    intercept=10., hardening=-500., parallel_young=60.,
    parallel_poisson=.2, stress_unit="MPa")
```

The cone is a tr(σ) + b q = k + H p, where q is the von Mises stress,
a is `pressure_slope`, b is `mises_factor`, k is `intercept`, and H is
`hardening`. The associated flow has plastic arc increment
dp = √(2 dPE:dPE / 3). Output `PE` and `PBAR` belong to the cone.
The optional parallel branch experiences the same total strain and adds
its isotropic elastic stress and tangent. It is disabled by default.

For H < 0, a smooth trial multiplier reaching p = −k/H exhausts the
primary branch irreversibly; only the parallel branch can then carry load.
No compressive recovery, nonassociated flow, finite-strength apex return
or fracture-energy regularization is supplied. A fully exhausted solid
without support may have singular global stiffness. For plane stress use the
separate `PlaneStressDruckerPrager` law; its instantaneous strength drop
does not describe progressive softening.

## Modified Cam-Clay

```python
law = c.ModifiedCamClay(
    void_ratio=.7, preconsolidation_pressure=2., cohesion=.4,
    critical_state_slope=1.15, compression_index=.15, swelling_index=.025,
    shear_modulus=200., stress_unit="MPa")
```

The yield surface is P(P−C) + (q/M)² = 0. Define the positive offset c as
`cohesion`, P = c − tr(σ)/3 and C as the shifted cap. With initial void
ratio e₀, swelling index κ and compression index λ (natural logarithms),

- P = c exp[−(1+e₀)(tr(ε)−TRAP)/κ];
- C = (c + preconsolidation pressure) exp[−(1+e₀) TRAP/(λ−κ)].

`TRAP` is signed volumetric plastic strain (negative in compression);
`PE_DEV` is the deviatoric plastic strain. The return solves the yield
and volume equations together, normalized by the old cap pressure. Its
consistent tangent can be nonsymmetric in combined shear and compaction;
retain the full matrix even though the flow rule is associated.
This law starts stress-free, requires c > 0 and λ > κ > 0, and uses a
constant elastic shear modulus. It does not solve pore pressure or drainage.

## Temperature-dependent Lemaitre-type damage

```python
from agentfem.materials import TemperaturePropertyTable

law = c.ThermalLemaitreDamage(
    young=200000., poisson=.25, yield_stress=300., hardening_strain=.2,
    hardening_stress=TemperaturePropertyTable([290., 410.], [600., 480.], unit="MPa"),
    secant_expansion=TemperaturePropertyTable(
        [290., 350., 410.], [1.e-5, 1.5e-5, 2.e-5], unit="1/K"),
    reference_temperature=300., expansion_reference_temperature=290.,
    critical_damage=.4, rupture_strain=.15, damage_threshold=.002,
    stress_unit="MPa")
```

Supply a prescribed Kelvin history to `model.step(..., temperature=...)`.
The two tables can have different knots; neither may extrapolate. The
expansion coefficient is secant relative to B = `expansion_reference_temperature`.
Free linear strain is α(T)(T−B) − α(T₀)(T₀−B), where T₀ =
`reference_temperature`. The undamaged uniaxial stress table specifies σh
at **total** strain εh = `hardening_strain`. The linear plastic slope is
(σh−σy)/(εh−σh/E). It must be nonnegative and cover the calibration interval.

At fixed temperature the J2 return uses the previous intact fraction:
ΔR = (1−Dold) ΔP. `P` is accumulated plastic strain, `R` is the hardening
coordinate, and `PLASTIC` is the plastic strain tensor in six components.
For effective mean stress m and updated strength Y, the damage increment is

ΔD = ΔPactive [2(1+ν)Y²/3 + 3(1−2ν)m²] / S₀.

Only the part of ΔP above `damage_threshold` is active. S₀ is the integral
of Y² over the calibration interval from this threshold to `rupture_strain`,
divided by `critical_damage`. Stress is (1−D) times the effective stress.
The nonsymmetric mechanical tangent includes the damage derivative at fixed
temperature. Refine the time increments to check the staggered update.
Reaching critical damage or leaving the hardening segment rejects the trial.
This model has no element deletion, heat generation, or post-rupture law.

## Verification boundary

Run `python -m pytest -q tests/test_pressure_damage_materials.py`. Controls
include exact uniaxial flow, elastic unloading, parallel support after
exhaustion, isotropic compression, mixed shear, Pa/MPa scaling, free thermal
expansion, uniaxial damage, and central differences with prior state.
Three HEX8 checks exercise the shared step: free lateral contraction,
hydrostatic compaction and free thermal expansion. These checks cover
material integration and homogeneous fields, not validation against a
real material or mesh-independent prediction of failure.
