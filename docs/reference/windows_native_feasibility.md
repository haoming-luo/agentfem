# Native Windows feasibility · what has actually been tested

**2026-12-20 · research for the [portable project plan](../portable_projects.md)**.
No native Windows process ran in these experiments. The current installation
route is [WSL2](../windows_agent_installation.md).

## Why keep DOLFINx

- [DOLFINx 0.11 installation](https://github.com/FEniCS/dolfinx/blob/v0.11.0/README.md#installation):
  the Windows Conda route is beta. PETSc is absent and normal just-in-time
  compilation (JIT) needs Visual Studio. The
  [conda-forge recipe](https://github.com/conda-forge/fenics-dolfinx-feedstock/blob/main/recipe/recipe.yaml#L177-L198)
  installs Windows compiler **activation**, not a working compiler.
  Intel MPI and MPI-enabled HDF5 remain in this dependency graph even for
  one process. Qualify the bundled runtime, not a random launcher on PATH.
- The [official Poisson and elasticity example](https://docs.fenicsproject.org/dolfinx/v0.11.0/python/demos/demo_pyamg.html)
  assembles a SciPy-compatible sparse matrix and solves in serial. Use
  [SciPy's direct solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.spsolve.html)
  as the small-system reference before adding a preconditioner.
- [Form creation](https://raw.githubusercontent.com/FEniCS/dolfinx/v0.11.0/python/dolfinx/fem/forms.py):
  `compile_form` calls JIT; `create_form` binds an already compiled form.
  [Expression evaluation](https://docs.fenicsproject.org/dolfinx/v0.11.0/python/_modules/dolfinx/fem/function.html#Expression)
  can trigger JIT again. The [C++ Poisson build](https://github.com/FEniCS/dolfinx/blob/v0.11.0/cpp/demo/poisson/CMakeLists.txt)
  illustrates build-time FFCx generation, not a ready-made Python installer.

## One build, two heat solves · ran on macOS arm64

From the repository root in a DOLFINx 0.11 environment with a compiler:

```sh
python -B validation/portability/precompiled_heat.py
```

This development probe requires a source checkout and a compiler on the build
host. One child builds the two Q1 forms. Only its extension modules are copied to a
private temporary directory. The build cache is removed before a fresh child
binds the forms to new meshes, facet sets and constants. The consumer raises
if `dolfinx.jit.ffcx_jit` is called. Both children must exit normally.

For the [standard heat problem](https://github.com/haoming-luo/agentfem/blob/b082215c/src/agentfem/templates/steady-heat/case.py),
heat flux in W/m² is `q = 100 / (1/k + 1/25)`. At distance x metres,
`T = 400 − q x/k` in K. Check every node and the hot-edge reaction against
`0.2 q` W. Maximum allowed absolute errors: 1e-8 K and 1e-7 W.

| Cells | k, W/(m K) | Cold edge, K | Max temperature error, K | Heat rate error, W |
| --- | ---: | ---: | ---: | ---: |
| 30 × 6 | 45 | 364.2857142857 | 2.03e-11 | 5.46e-10 |
| 17 × 6 | 15 | 337.5000000000 | 7.62e-12 | 8.43e-11 |

Same host and interpreter: CPython 3.11.15, DOLFINx/Basix/FFCx 0.11.0,
UFL 2026.1.0, CFFI 2.0.0, mpi4py 4.1.2, NumPy 2.4.6, SciPy 1.17.1.
PETSc support was present. This isolates reuse; it does not test a PETSc-free
build, Windows DLLs, installed AgentFEM or field export. The probe uses
version-specific form bindings. Never load binaries supplied by projects.

## Installed project · macOS control (0.5.6 experiment)

Built the Python wheel with optional native accelerators off. Built the
FFCx pack separately, installed it at `<prefix>/share/agentfem/forms-v1`,
and ran the installed CLI from outside the checkout. The projects used
Chinese names with spaces. Both paths ran doctor, init, check --runtime,
run, inspect and verify. XDMF/H5 readback checked every node; the serial
route also checked the hot-edge reaction. Limits: 1e-8 K, 1e-7 W.

| Nodes | k | Max error PETSc (K) | Max error serial (K) | Serial reaction error (W) |
| ---: | ---: | ---: | ---: | ---: |
| 217 | 45 | 2.28e-11 | 2.44e-11 | 5.88e-10 |
| 126 | 15 | 6.88e-12 | 7.45e-12 | 8.15e-11 |

The same template ran unchanged on both paths (SHA-256
`ac395b4a877decc1d1859239c81fff65e3e854d5a37303a0057ca2c3d83bb545`).
The second case changes only the mesh and conductivity. This Mac has
PETSc installed: the serial test blocks the Python bindings and JIT
and emulates a non-PETSc DOLFINx build. It is **not** a Windows result.

Reproduce in a disposable prefix with the matching wheel installed:

```sh
python validation/portability/build_forms.py "$PREFIX/share/agentfem/forms-v1" --cache "$CACHE"
python validation/portability/verify_installed.py petsc "$WORK/control"
python validation/portability/verify_installed.py emulate "$WORK/serial"
```

Use fresh paths; PREFIX is the active interpreter's sys.prefix. The
[Windows experiment](../../.github/workflows/windows-native-forms.yml)
transfers the locked stack, installed-use wheel and compiled forms to a
second runner. Its `windows` mode checks the actual PETSc-free build.
Hosted runners include developer tools: removing those from PATH and
blocking JIT tests the execution path, not first installation on a blank PC.

## Solver comparison · exploratory, not a release fixture

On the same Mac, a separate one-process calculation used the
[static-solid template inputs](https://github.com/haoming-luo/agentfem/blob/b082215c/src/agentfem/templates/static-solid/case.py):
210 displacement DOFs, plane strain, Q1, E = 210 GPa, ν = 0.30.
DOLFINx block assembly converted to CSR, zero-clamp free DOF elimination
and SciPy `spsolve` were compared with PETSc `preonly` + LU for the same
weak form. Maximum absolute component 0.427423972 mm, energy 42.73026547 J,
vertical reaction 200,000 N. Maximum displacement difference 2.41e-17 m;
energy difference 1.97e-11 J. These observations motivate the installed
comparison; do not use them as an independent reference for the physics.

## Windows package resolution · simulated from macOS

Conda-forge `win-64` dry run, Mamba 2.5.0. These are research commands for
a POSIX host, **not user installation instructions**. The virtual Windows
version is scoped to this command. Use a fresh unused prefix.

```sh
CONDA_SUBDIR=win-64 CONDA_OVERRIDE_WIN=10.0.22631 mamba create \
  --dry-run --platform win-64 --no-rc --override-channels -c conda-forge \
  --prefix /tmp/agentfem-check-only-win-3.13 --json \
  python=3.13 fenics-dolfinx=0.11 numpy scipy h5py mpi4py matplotlib-base \
  python-gmsh packaging 'pyvista>=0.46' 'trame>=3.12,<4' 'trame-vtk>=2.10,<3' \
  'trame-vuetify>=3,<4' 'imageio>=2.31' 'imageio-ffmpeg>=0.4.9'
```

Repeat for ordinary CPython 3.11, 3.12, 3.13 and 3.14. All four resolved.
This checks the selected dependencies, not the AgentFEM package, native
accelerators, installation or DLL loading. Use matching `__win` metadata;
a misleading missing `__unix` error in the initial cross-solve was not
evidence against a Python version. The 3.13 core dependency resolution was also checked
with Conda. Preserve actual locks and hashes before qualification.

| CPython 3.13.18 resolution | Packages | Sum of package bytes |
| --- | ---: | ---: |
| As above, MKL | 248 | 550,248,173 |
| Same including viewer, add `libblas=*=*openblas` | 248 | 437,140,633 |
| Baseline without the last six viewer requests | 220 | 539,682,985 |

Sum `actions.LINK[].size`; this includes packages already in a local cache.
It is **not** installed size or final installer size. Index contents change.
Both baseline and no-viewer solutions included Qt and VTK. Compare OpenBLAS
and MKL at fixed thread counts before cutting user-facing tools. Measure
numerics, solve time, cold startup and the actual delivered bytes.

**Python decision:** retain 3.11 compatibility, qualify standard x64 3.13
first, keep 3.12 as the fallback candidate and 3.14 as a probe. Do not force
working projects to upgrade. [CPython support dates](https://devguide.python.org/versions/)
extend to October 2027, 2028, 2029 and 2030 respectively for 3.11–3.14.
The [DOLFINx recipe](https://github.com/conda-forge/fenics-dolfinx-feedstock/blob/main/recipe/recipe.yaml#L6-L10)
uses a 3.12 stable ABI for newer compatible builds. This explains the
`py312` package name under 3.13; it does not apply to every extension.
[FFCx's Windows cache key](https://github.com/FEniCS/ffcx/blob/v0.11.0/ffcx/codegeneration/jit.py#L116-L136)
includes the extension suffix. Build for each supported target and validate
binary identity; do not distribute a developer's cache.

## What would change the decision

A clean Windows host must accept the packaged forms without a developer
toolchain, bind the changed inputs and recover fields and balances. Check
the actual [hosted image inventory](https://github.com/actions/runner-images/blob/main/images/windows/Windows2025-Readme.md)
before using CI results: preinstalled tools can hide missing dependencies.
A missed form, DLL conflict, incompatible ABI or unexpected compiler invocation
blocks the native default. Record the first failure and the exact artifact.
The [acceptance sequence](../portable_projects.md) remains open.
