# Thermomechanical energy ledger: independent design gate

Status: research/design, not an admitted result channel. The reversible-heat
solver and its existing heat ledger remain unchanged by this research. Their
separate full regression has completed. Do not rename the mechanical residual as a total-energy
residual.

## Basis and sources

The [COMSOL linear-elastic theory](https://doc.comsol.com/6.4/doc/com.comsol.help.sme/sme_ug_theory.06.026.html)
derives entropy from the temperature derivative of Helmholtz free energy.
Its [thermoelastic background](https://doc.comsol.com/6.4/doc/com.comsol.help.mems/mems_ug_sme.08.7.html)
uses a stress-based entropy description and constant-stress heat capacity.
The [COMET-FEniCSx coupled tour](https://bleyerj.github.io/comet-fenicsx/tours/multiphysics/thermoelasticity_full/thermoelasticity_full.html)
instead illustrates a linearized, constant-strain-capacity formulation. These
are methodological references, not executed commercial comparisons. Read
2026-11-30. Do not mix their capacity conventions or reference linearizations.

For the current constant-property small-strain route, let C denote volumetric
constant-stress heat capacity, alpha linear expansion, theta=T-Tref and
e=epsilon-epsilon_creep-alpha*theta*I. An independently derived potential
consistent with the admitted heat equation is

    psi = 0.5 e:Ce:e + C*(theta - T*log(T/Tref))
    s = alpha*tr(sigma) + C*log(T/Tref)
    u = psi + T*s = 0.5 e:sigma + alpha*T*tr(sigma) + C*theta.

These quantities are per reference volume. The temperature-dependent cross
term is essential: elastic energy plus sensible heat alone is not total
internal energy. The effective constant-strain capacity follows from this
potential, Cepsilon=C-9*K*alpha^2*T, matching the existing positivity check.

## Discrete identity to verify before implementation

For an accepted backward-Euler window with endpoint work W=integral(sigma1:
Delta_epsilon), creep work D=integral(sigma1:Delta_epsilon_creep), outward heat
Q and conversion fraction beta, define

    B = integral(0.5 Delta_sigma:Ce^{-1}:Delta_sigma
                 + alpha*Delta_T*tr(Delta_sigma)).
    Delta_U + Q + (1-beta)*D + B = W.

B is a signed time-discretization defect, not additional physical heat or a
nonnegative damage measure. The unconverted fraction is an explicitly tracked
mechanical dissipation channel, not an invented material storage law.
Evaluate increments directly to avoid subtracting two large absolute thermal
energies. Use original quadrature temperatures/stresses, not visual recovery.

## Admission gates

1. Independently differentiate the potential: stress, entropy and capacity;
   compare central differences with convergence and declared roundoff scales.
2. Random finite endpoint states satisfying the heat equation: discrete
   identity relative error <1e-11 against the largest energetic term. Include
   positive/negative trace change, changing temperature, beta=0 and beta=1.
3. Independent reversible elastic cycle, insulated creep, restrained relaxation
   and conducting rod. Total balance and separately computed work must agree;
   B must decrease with time refinement but is not forced positive.
4. Framework output, if admitted, reuses the existing heat history and state
   transaction. No second solver, no per-project calculator. Rejection,
   restart, archive and output units must preserve the same channel meaning.
5. Keep the existing checkpoint version readable. If added history cannot be
   recovered from old records, explicitly distinguish availability rather than
   fabricate missing energy values or silently invalidate supported recovery.

An independent derivation/test may be retained without shipping new channels
this sprint. It must not delay promotion of the already measured execution
improvements or inflate the verified material scope.

## Initial derivation evidence

`tools/test_thermo_energy_derivation.py` passes the potential derivatives and
300 random discrete endpoint checks, including both signs of temperature
change and three conversion fractions. The first direct absolute-energy
subtraction failed at 1.53e-11 relative error because the small increment was
formed by subtracting large thermal energies. Its failure is retained in
`2026-11-30-thermo-energy-derivation.xml`. Computing the increment directly,
as required above, passes the unchanged 1e-11 gate in
`2026-11-30-thermo-energy-increment-derivation.xml`. This is a derivation check,
not yet a structural energy-output acceptance.

The next isolated structural gate uses homogeneous unit-volume insulated
fixtures: constant traction, restrained relaxation and a reversible signed
traction cycle. Integrate endpoint traction work directly on the loaded face,
independently of the stress/strain contraction. Require each normalized
first-law residual <1e-7 and boundary-versus-volume work error <1e-8, using
the largest energetic term or 1 J as denominator. Use 16/32/64 windows (per
leg for the cycle); the nontrivial signed-defect absolute accumulation must
decrease. These gates precede the new structural probe and do not alter the
existing heat-balance 1e-8 gate. No additional public history is admitted yet.

All three structural screens pass on the installed candidate. Maximum
normalized first-law residuals are 1.10e-10 (traction), 6.48e-9 (relaxation)
and 2.83e-8 (reversible cycle). Boundary-versus-volume work discrepancies are
below 6.13e-12. Absolute discrete-defect accumulation decreases from 1244.8
to 685.8 to 362.3 J for relaxation, and 6225 to 3112.5 to 1556.25 J for the
cycle. The steady-traction defect is roundoff-sized and is not required to
decrease monotonically. Evidence: `2026-11-30-thermo-energy-structure-first.xml`.
This verifies insulated structural identities; a conducting total-energy
ledger and its public/restart schema remain separate pending work.

For the conducting check, use the existing nonuniform Arrhenius rod geometry
but independently integrate energy from original quadrature stress, strain,
creep strain and temperature. Compute loaded-face work separately. Recover
outward heat from the independently assembled weak heat-equation boundary
reaction; this is the discrete boundary exchange, not a pointwise Fourier
flux claim. Require normalized first-law residual <1e-7 and independent work
agreement <1e-8, with 1e-8 J as a small-specimen normalization floor. Compare
the integrated boundary exchange with direct endpoint-gradient Fourier flux
under 8/16/32-cell refinement; require decreasing error and <10% on the
finest mesh. Keep the two heat estimates distinct rather than forcing the
nonconforming endpoint gradient to satisfy the discrete identity exactly.

The conducting probe passes its discrete first-law and work gates: maximum
normalized residual 1.38e-8, work discrepancy 4.39e-10. Its separate raw-gradient
flux-convergence gate fails: integrated differences for 8/16/32 cells are
1.703%, 0.0203%, 0.2343%. A diagnostic time-L1 norm gives 1.703%, 0.2187%,
0.2343%, so summation cancellation alone does not resolve the nonmonotonicity.
Do not label the whole conducting admission passed or loosen the frozen gate.
The first fixture also selected a strip of side faces when forming endpoint
work; explicit facet tagging fixes that test defect. All original reports
remain. Further gradient recovery is a separate bounded investigation, not a
reason to hold up the already verified discrete solver/resource improvements.

## Bounded explanation of the conducting discrepancy

A separate diagnostic identifies the complete difference on this straight
Q1 rod, without changing the solver, the original gate or either heat value.
For the endpoint temperature test functions, assemble the volume contribution
`capacity * temperature_rate - physical_heat_source`. Its boundary-DOF sum,
times dt, equals `raw_gradient_outflow - weak_reaction_outflow` to a maximum
normalized 5.37e-13 over the 8/16/32/64/128-cell screens. The contribution
changes sign between 8 and 16 cells, explaining the misleading small error
on 16 cells. Subsequent raw-gradient differences decrease from 0.2343% to
0.1738% to 0.1011% on 32/64/128 cells. The discrete first-law and independent
work gates remain satisfied. The original coarse monotonicity gate is still
recorded as failed, not retroactively redefined.

This agrees with the distinction between direct gradient/stress integration
and variationally consistent reactions described by
[COMET-FEniCSx](https://bleyerj.github.io/comet-fenicsx/tips/computing_reactions/computing_reactions.html)
and [COMSOL's reaction operator](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_definitions.21.039.html).
The algebra and measurements here are independently implemented. They do not
establish a local flux reconstruction for arbitrary meshes or admit a new
public total-energy channel. Keep both heat observables named distinctly.
