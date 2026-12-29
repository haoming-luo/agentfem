# AgentFEM 0.5.5 development · Thermal accuracy

**A quarter of the elements, 24% fewer displacement unknowns and 94.7% less radial stress error** in the hot-cylinder study below. We held the physical problem fixed and changed the field order and mesh. This measures accuracy per discretization size. It does not measure wall time.

## Reproduce the numbers

Install the wheel built from this revision. Copy this directory outside the checkout and run the following with one MPI rank and Python assertions enabled.

```sh
python verify.py > my-thermal-results.json
```

[Recorded values](measurements.json) use macOS arm64, Python 3.11 and DOLFINx 0.11. The script evaluates 22 transient, 68 convection and three cylinder runs. The tests check the prescribed boundary history, a separately assembled Q1 solution, modal truncation, point temperatures and unsmoothed field errors. The increment counts omit setup and factorization costs. All comparison figures for other products come from published manuals.

## 1. Resolve stress through the wall

The [solids4foam hot cylinder](https://www.solids4foam.com/tutorials/more-tutorials/solid-mechanics/thermoelasticity/hotCylinder.html) has radii 0.5 and 0.7 m, a 100 K temperature difference, traction-free cylindrical surfaces and zero axial strain. AgentFEM solves heat conduction first, transfers the field and solves for displacement on a quarter cylinder. Both orders use quadratic geometry, one axial element and order-10 error quadrature. The reference uses logarithmic temperature and closed-form radial and hoop stresses. Each stress error is a relative volume L2 norm before smoothing.

| Field order | Elements | Displacement DOFs before constraints | Radial error | Hoop error |
|---|---:|---:|---:|---:|
| Q2 | 16 × 64 × 1 | 38,313 | 0.595397% | 0.027126% |
| Q3 | 8 × 32 × 1 | 29,100 | 0.031634% | 0.001441% |
| Q3 | 12 × 48 × 1 | 64,380 | 0.009388% | 0.000428% |

The benchmark retains Q2 by default. To rerun the smaller Q3 case directly use

```python
from agentfem import benchmarks

check, result = benchmarks.thermal_cylinder_benchmark(
    radial_cells=8, angular_cells=32, field_degree=3, metric_degree=10
)
print(check.as_dict())
```

## 2. Check the whole heating cycle

[NAFEMS T3 in the Abaqus guide](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t3.htm) specifies 36.60 °C at x = 80 mm after 32 s. The published DC2D4 [coarse](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/nt3xx24c.inp) and [fine](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/nt3xx24f.inp) inputs use 0.07854 rad/s and 1 s steps. We used equivalent 2D strips, shifting the transverse origin and using kelvin internally.

| Axial elements | Published DC2D4 | AgentFEM Q1 | Independent row-sum lumped Q1 |
|---|---:|---:|---:|
| 5 | 34.54 °C | 40.281 °C | 34.538 °C |
| 10 | 35.51 °C | 36.893 °C | 35.506 °C |

AgentFEM is farther from the target on the first grid and closer on the second. Independent consistent-capacity Q1 reproduces the AgentFEM history. Row-sum lumping reproduces the tabulated endpoints to display precision. These are separate discretizations.

For the higher-accuracy study use the mathematical frequency π/40. A complex harmonic solution plus a decaying sine series enforces zero initial temperature rise. Its 32 s value is 36.603116 °C. We sampled the solution at all 32 integer seconds. With 40 quadratic elements, backward Euler at 0.125 s gives 36.540875 °C and an RMS error of 0.061601 °C. The [Richardson](https://www.grc.nasa.gov/www/wind/valid/tutorial/spatconv.html) estimate from independent runs at 1, 0.5 and 0.25 s gives **36.603020 °C and RMS error 0.000413 °C**. The estimate combines values at common times as (8T₀.₂₅ − 6T₀.₅ + T₁)/3. The three runs take 224 increments in total versus 256 for the direct solution. The estimate is a separate postprocessing experiment. No extrapolated value enters the solver or its restart state. Two additional periods of 60 and 120 s also had peak sample errors below 0.003 °C. Discontinuous loading and irreversible histories need separate evaluation.

## 3. Check convection on two independently tagged edges

[NAFEMS T4](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t4.htm) places E at (0.6, 0.2) m. The published target is rounded to 18.3 °C. [COMSOL's mapped quadratic example](https://doc.comsol.com/5.4/doc/com.comsol.help.models.mph.heat_convection_2d/models.mph.heat_convection_2d.pdf#page=3) lists 18.265 °C on 9 × 15 elements. AgentFEM obtains 18.265041 °C on that grid. For smaller errors we used a separate series solution with roots z tan(z) = hW/k. The series gives 18.25375654 °C for h = 750 W/(m² K).

| Temperature DOFs | Q2 absolute error at E | Q3 absolute error at E |
|---:|---:|---:|
| 589 | 0.011284 °C | 0.028917 °C |
| 2,257 | 0.000344 °C | 0.0000133 °C |
| 8,833 | 0.0000209 °C | 0.000000294 °C |

Equal DOF counts use different meshes. Q3 loses on the smallest grid. The data include four more convection coefficients, three extra stations and two grading experiments that did not consistently improve accuracy. The error vector lists E followed by (0.3, 0.5), (0, 0.8) and (0.6, 0.5) in metres. Grading true clusters nodes towards the right and bottom, x towards the right alone. All tables use uniform meshes.

The T4 reproduction exposed a failure when separate boundary selections supplied different facet-tag objects. The thermal lowering now partitions the active surface terms and shares one integration measure, leaving the user's model intact. Automated tests exercise equal marker numbers, overlaps, time-varying flux and convection, steady and transient solvers, and tabulated conductivity.
