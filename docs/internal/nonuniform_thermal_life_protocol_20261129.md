# Nonuniform temperature → relaxation → local life verification

Protocol frozen before numerical execution, 2026-11-29.

Use the existing steady heat and implicit creep Steps, not a new solver.
A 1 mm cube has T=400 K at x=0 and T=450 K at x=1, insulated other faces,
constant conductivity and no source: T(x)=400+50x K exactly. Transfer the
solved field to a homogeneous Arrhenius Norton material (E=200000 MPa,
nu=0.3, Aref=1e-4/s, Q=40000 J/mol, Tref=400 K, stress scale 100 MPa, n=3).
Thermal expansion is zero to isolate spatial temperature-dependent kinetics.

Constrain ux=uz=0 and impose uy(0)=0, uy(1)=tau0/G, tau0=50 MPa.
This is constrained simple shear, not a traction-free cube. Pure shear is
compatible with uy(x); equilibrium makes tau_xy constant along x.
For the continuum limit, define Abar=integral_0^1 A(T(x)) dx and
k=9 G Abar/100^3. Then tau(t)=(tau0^-2+2kt)^-1/2 and
CE_xy(x,t)=A(T(x))/Abar*(tau0-tau(t))/(2G).
The factor nine follows directly from associated Mises creep with q=sqrt(3)tau.

Independent references use SciPy quadrature and these closed forms, not the
AgentFEM constitutive update. A second reference solves the scalar backward-
Euler equation tau_new+k*dt*tau_new^3=tau_old, solely to isolate spatial from
temporal error. It is not the continuous-reference acceptance substitute.

Frozen checks:

1. Solved nodal and recorded quadrature temperatures agree with 400+50x within
   1e-8 K; all recorded points retain physical positions and units.
2. Meshes with 4/8/16 cells along x at a fixed 64 increments: volume/quadrature
   stress relative L2 and CE_xy relative L2 against the discrete-time continuum
   reference decrease on refinement; final errors <5%. (Q1 displacement does
   not represent the nonlinear strain field exactly.)
3. At 16 cells, 32/64/128 increments approach the continuous stress reference;
   final mean-stress error <1%, with non-increasing error. Record spatial floor
   separately; do not infer temporal order after reaching it.
4. At each recorded material point, on the common interval [0.25,2] s, compare
   fatigue half-cycle and temperature-dependent time-fraction damage with
   independent integrals. Synthetic Basquin (1000,-0.5), no mean correction;
   synthetic rupture rate A(T)/Aref*(abs(tau)/100)^3/1000 per second.
   Final damage relative errors <5%; no engineering material lifetime claim.
5. Joint checkpoint/restart and NPZ history reload preserve same-point damage
   (relative 1e-10, absolute 1e-12); different-point pairing remains rejected.

This is an analytical manufactured loading benchmark, not an executed commercial
solver comparison or P92 calibration. External reference expansion remains
separate: Abaqus cylindrical-shell thermal-stress verification and the
solids4foam hotCylinder analytical thermoelastic example provide realistic
nonuniform thermal-stress checks, but do not supply this creep reference.
