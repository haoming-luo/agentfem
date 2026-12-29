# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Evidence-based platform and runtime support reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from importlib import import_module, metadata
import json
import os
import platform as _platform
from pathlib import Path
import shutil
import subprocess
import sys

from . import dependencies
from .mpi_runtime import audit_mpi_runtime


_SCIENTIFIC_RUNTIME_EXCLUSIONS = (Path("knowledge/benchmarks"),)


@dataclass(frozen=True)
class PlatformSupport:
    """One operating-system support decision with explicit limitations."""

    system: str
    route: str
    level: str
    evidence: tuple[str, ...]
    limitations: tuple[str, ...] = ()

    @property
    def recommended(self) -> bool:
        return self.level in {"ci_verified", "developer_verified", "recommended"}

    def summary(self) -> dict[str, object]:
        return {
            "system": self.system,
            "route": self.route,
            "level": self.level,
            "recommended": self.recommended,
            "evidence": self.evidence,
            "limitations": self.limitations,
        }

    def format(self) -> str:
        lines = [
            f"AgentFEM platform: {self.route}",
            f"  support level: {self.level}",
        ]
        lines.extend(f"  evidence: {item}" for item in self.evidence)
        lines.extend(f"  limitation: {item}" for item in self.limitations)
        return "\n".join(lines)


@dataclass(frozen=True)
class RuntimeReport:
    """Compact runtime inventory for bug reports and agent inspection."""

    platform: PlatformSupport
    python: str
    machine: str
    operating_system: dict[str, str]
    packages: dict[str, str | None]
    mpi: dict[str, object]
    numerics: dict[str, object]
    toolchain: dict[str, object]
    optional: tuple[dependencies.DependencyStatus, ...]
    execution: dict[str, object]
    workspace: dict[str, object]
    required: dict[str, dict[str, object]] = field(default_factory=dict)

    @property
    def solver_ready(self) -> bool:
        """Whether the selected runtime can load its required components (not a solve)."""

        return bool(
            ("precompiled_forms" in self.required or self.toolchain["jit_ready"])
            and self.packages.get("fenics-dolfinx")
            and self.required
            and all(item["available"] for item in self.required.values())
        )

    def summary(self) -> dict[str, object]:
        return {
            "schema": "agentfem.runtime-report",
            "schema_version": "0.1.0",
            "solver_ready": self.solver_ready,
            "platform": self.platform.summary(),
            "python": self.python,
            "machine": self.machine,
            "operating_system": dict(self.operating_system),
            "packages": dict(self.packages),
            "required": {name: dict(item) for name, item in self.required.items()},
            "mpi": dict(self.mpi),
            "numerics": dict(self.numerics),
            "toolchain": dict(self.toolchain),
            "optional": tuple(item.summary() for item in self.optional),
            "execution": dict(self.execution),
            "workspace": dict(self.workspace),
        }

    def check_requirements(self, names) -> list[dict[str, str]]:
        """Check explicit runtime prerequisites without importing a project or starting a solve."""
        from ._runtime_requirements import check_requirements

        return check_requirements(self, names)

    def format(self) -> str:
        lines = [self.platform.format(), f"  Python: {self.python}", f"  machine: {self.machine}"]
        lines.append(
            f"  Solver readiness: {'ready' if self.solver_ready else 'not ready'}"
        )
        lines.append(
            "  OS: "
            f"{self.operating_system['system']} {self.operating_system['release']}"
        )
        lines.extend(
            f"  {name}: {version or 'not installed'}"
            for name, version in self.packages.items()
        )
        for name, item in self.required.items():
            if not item["available"]:
                lines.append(f"  error: {item['code']}: {name}: {item['error']}")
        if any(not item["available"] for item in self.required.values()):
            if "precompiled_forms" in self.required:
                lines.append("  Repair the matching native installation and rerun doctor.")
            else:
                lines.append("  Repair dependencies in the active environment using its selected channel, "
                             "then rerun doctor.")
        lines.append(f"  MPI vendor: {self.mpi['vendor']}")
        lines.append(f"  MPI ranks: {self.mpi['rank_count']}")
        forms = self.required.get("precompiled_forms")
        if forms is not None:
            inspection = forms.get("inspection", "unavailable")
            lines.append(f"  Precompiled forms (serial): {inspection}, "
                         f"{len(forms.get('scopes', ()))} groups. See required.precompiled_forms in doctor --json.")
            lines.append("  This route does not use PETSc or compile forms at solve time.")
        else:
            lines.append(f"  PETSc scalar: {self.numerics['petsc_scalar_type']}")
            lines.append(f"  FEniCSx JIT toolchain: {'ready' if self.toolchain['jit_ready'] else 'not ready'}")
            lines.append(f"  C compiler: {self.toolchain['c_compiler'] or 'not found'}")
        if forms is None and not self.toolchain["jit_ready"] and self.packages.get("fenics-dolfinx"):
            lines.append(
                "  error: a C compiler is required to JIT-compile new UFL forms"
            )
        lines.append(f"  MPI launcher: {self.mpi['recommended_launcher']}")
        lines.append(f"  MPI launcher status: {self.mpi['code']}")
        lines.append(f"  Python executable: {self.execution['python_executable']}")
        lines.append(f"  imported AgentFEM: {self.execution['imported_package']}")
        lines.append(
            "  installed distribution: "
            f"{self.execution['installed_distribution'] or 'not installed'}"
        )
        lines.append(f"  runtime mode: {self.execution['mode']}")
        protected = self.workspace["protected_from_distribution_removal"]
        lines.append(
            "  project workspace: "
            f"{self.workspace['link']} ({'protected' if protected else 'not protected'})"
        )
        if self.workspace.get("warning"):
            lines.append(f"  warning: {self.workspace['warning']}")
        if self.execution["distribution_mismatch"]:
            runtime = self.execution.get("runtime_version")
            installed = self.execution.get("distribution_version")
            if self.execution.get("version_mismatch"):
                lines.append(
                    "  warning: executing AgentFEM "
                    f"{runtime}, but installed distribution metadata reports "
                    f"{installed}; a source checkout or stale wheel is shadowing "
                    "the environment"
                )
            else:
                lines.append(
                    "  warning: the imported AgentFEM package differs from the "
                    "installed distribution; a source checkout may be shadowing "
                    "the environment"
                )
        if (self.execution.get("package_within_environment") is False
                and self.execution.get("mode") != "source_checkout"):
            lines.append("  warning: AgentFEM is imported from outside this Python environment; "
                         "inspect shared site-packages/.pth/PYTHONPATH before accepting an installation.")
        if self.mpi["path_mismatch"]:
            lines.append(
                "  warning: PATH mpiexec differs from the active environment; "
                "AgentFEM will use the environment launcher"
            )
        elif not self.mpi["compatible"]:
            lines.append(f"  error: {self.mpi['message']}")
        lines.extend(
            f"  optional {item.package}: "
            f"{item.version if item.available else 'not installed'}"
            for item in self.optional
        )
        for name, item in self.execution.get("accelerators", {}).items():
            lines.append(f"  accelerator {name}: {item['status']}")
            if item.get("error"):
                lines.append(f"    {item['error']['message']}")
        compute = self.execution.get("compute")
        if compute and "gpu_probes" in self.execution:
            gpu = compute["gpu"]
            lines.append(f"  compute default: {compute['default']} ({compute['visible_cpus']} visible CPUs)")
            if gpu["status"] == "visible":
                lines.append(f"  CUDA {gpu['device']}: {gpu['name']} "
                             f"({gpu['free_bytes'] / 2**30:.2f} GiB free)")
        for name, item in self.execution.get("gpu_probes", {}).items():
            lines.append(f"  optional GPU {name}: {item['status']}")
            if item.get("reason"):
                lines.append(f"    {item['reason']}")
        return "\n".join(lines)


def support_for(
    system: str,
    *,
    wsl: bool = False,
    wsl_version: int | None = None,
) -> PlatformSupport:
    """Return the first-release support tier for an operating-system route."""

    selected = str(system).strip().lower()
    if selected == "linux" and wsl and wsl_version == 1:
        return PlatformSupport(
            system="Windows",
            route="Windows via WSL1/Linux",
            level="unsupported",
            evidence=("Microsoft compatibility layer detected without a WSL2 kernel",),
            limitations=(
                "AgentFEM's Linux environment on Windows requires WSL2",
            ),
        )
    if selected == "linux" and wsl:
        return PlatformSupport(
            system="Windows",
            route="Windows via WSL2/Linux",
            level="recommended",
            evidence=(
                "uses the same conda-forge Linux FEniCSx/PETSc/MPI stack as CI",
                "all AgentFEM public workflows are filesystem- and terminal-based",
            ),
            limitations=(
                "GPU, GUI, ParaView, and host-file integration depend on the local WSL setup",
            ),
        )
    if selected == "linux":
        return PlatformSupport(
            system="Linux",
            route="native Linux",
            level="ci_verified",
            evidence=("full serial, MPI, wheel, and release smoke gates run on Ubuntu",),
        )
    if selected == "darwin":
        return PlatformSupport(
            system="macOS",
            route="native macOS with conda-forge/Homebrew-compatible FEniCSx stack",
            level="developer_verified",
            evidence=("maintainer development and release verification run on Apple Silicon",),
            limitations=("MPI launcher must match the mpi4py implementation",),
        )
    if selected == "windows":
        return PlatformSupport(
            system="Windows",
            route="native Windows",
            level="experimental",
            evidence=("The x64 Conda package uses serial precompiled forms. "
                      "See required.precompiled_forms.scopes and spaces for installed coverage.",),
            limitations=(
                "Unsupported forms require a JIT-enabled runtime. Native Windows uses one rank.",
                "the current PETSc-based solver path is not available as a standard conda-forge win-64 stack",
                "dolfinx_mpc 0.11 is unavailable on conda-forge win-64, so the distributed Abaqus equation workflow is excluded",
            ),
        )
    return PlatformSupport(
        system=system,
        route=f"native {system}",
        level="unverified",
        evidence=(),
        limitations=("No AgentFEM release evidence is recorded for this platform.",),
    )


def current_support() -> PlatformSupport:
    """Detect the current OS, including Windows Subsystem for Linux."""

    system = _platform.system()
    wsl_version = _wsl_version() if system == "Linux" else None
    return support_for(
        system,
        wsl=wsl_version is not None,
        wsl_version=wsl_version,
    )


def compute_report(*, probe_gpu=False):
    """Inspect local capacity. No project is executed."""
    from ._compute_profile import hardware
    return hardware(probe_gpu=probe_gpu)


def calibrate_compute(build, *, observe, repeats=3):
    """Time fresh CPU/GPU Steps. See docs/internal/gpu_execution.md.

    build(device) returns a new model Step for the same workload. observe(result)
    checks the physics and returns named numeric arrays for cross-device checks.
    This explicit operation runs one warm-up and at least three timed pairs.
    """
    from ._compute_profile import calibrate
    return calibrate(build, observe=observe, repeats=repeats)


def runtime_report(*, initialize_numerics: bool = True, load_kernels: bool = True,
                   probe_gpu: bool = False) -> RuntimeReport:
    """Return versions and optional integrations useful in issue reports.

    Data publication can inspect already loaded modules without starting
    MPI, PETSc or FEniCSx. Explicit readiness checks retain the initializing default.
    Only probe_gpu requests tiny numerical CUDA checks. They do not affect solver_ready.
    """

    # Report the code that is actually executing.  Development checkouts can
    # legitimately shadow an older installed distribution, in which case
    # importlib.metadata would otherwise describe the wrong AgentFEM runtime.
    from . import __version__ as runtime_version
    from .project import workspace_report

    core_packages = (
        "fenics-dolfinx",
        "fenics-ufl",
        "fenics-basix",
        "fenics-ffcx",
        "numpy",
        "mpi4py",
        "petsc4py",
        "h5py",
        "scipy",
        "packaging",
    )
    if probe_gpu and not initialize_numerics:
        raise ValueError("GPU probes require numerical initialization.")
    report = RuntimeReport(
        platform=current_support(),
        python=_platform.python_version(),
        machine=_platform.machine(),
        operating_system={
            "system": _platform.system(),
            "release": _platform.release(),
            "version": _platform.version(),
        },
        packages={
            "agentfem": runtime_version,
            **{name: _version(name) for name in core_packages},
        },
        mpi=_mpi_runtime(initialize=initialize_numerics),
        numerics=_numeric_runtime(initialize=initialize_numerics),
        toolchain=_compiler_runtime(),
        optional=(
            dependencies.status(
                "meshio",
                extra="mesh-formats",
                capability="External CAE mesh conversion",
            ),
            dependencies.status(
                "gmsh",
                extra="gmsh",
                capability="Gmsh model and .msh import",
            ),
            dependencies.status(
                "matplotlib",
                extra="visualization",
                capability="Plotting (installed by default; optional at runtime)",
            ),
            dependencies.status(
                "pyvista",
                extra="visualization",
                capability="In-process visualisation",
            ),
            dependencies.status(
                "torch",
                extra="ml",
                capability="PyTorch dataset and learning adapters",
            ),
            dependencies.status(
                "dolfinx_mpc",
                extra="parallel-mpc",
                capability="Distributed multi-point constraints",
            ),
        ),
        execution=_execution_identity(runtime_version=runtime_version),
        workspace=workspace_report().summary(),
        required=_required_runtime(initialize=initialize_numerics, load_kernels=load_kernels),
    )
    report.execution["compute"] = compute_report(probe_gpu=probe_gpu)
    if probe_gpu:
        from ._gpu_probe import probe
        report.execution["gpu_probes"] = probe()
    return report


def _required_runtime(*, initialize: bool = True, load_kernels: bool = True) -> dict[str, dict[str, object]]:
    """Probe actual imports, not just distribution metadata or an installed wheel."""

    modules = {
        "fenics-dolfinx": ("dolfinx",),
        "fenics-ufl": ("ufl",),
        "fenics-basix": ("basix",),
        "fenics-ffcx": ("ffcx",),
        "numpy": ("numpy",),
        "mpi4py": ("mpi4py.MPI",),
        "petsc4py": ("petsc4py.PETSc",),
        "h5py": ("h5py",),
        "scipy": ("scipy.linalg", "scipy.sparse.linalg"),
        "packaging": ("packaging.version",),
    }
    records = {}
    pack_counts = {}
    for package, imports in modules.items():
        if package == "petsc4py" and getattr(sys.modules.get("dolfinx"), "has_petsc", None) is False:
            package = "precompiled_forms"
            imports = ("agentfem.backends._compiled_forms",)
        if not initialize:
            loaded = package != "precompiled_forms" and all(
                sys.modules.get(module) is not None for module in imports
            )
            records[package] = {
                "available": True if loaded else None,
                "code": "AFM-RUNTIME-DEPENDENCY-READY" if loaded else "AFM-RUNTIME-DEPENDENCY-NOT-CHECKED",
                "error": None,
            }
            continue
        try:
            for module in imports:
                imported = import_module(module)
                if package == "precompiled_forms":
                    pack_counts = imported.probe(load=load_kernels)
        except Exception as exc:
            records[package] = {
                "available": False,
                "code": "AFM-RUNTIME-DEPENDENCY-UNAVAILABLE",
                "error": f"{type(exc).__name__}: {exc}",
            }
        else:
            records[package] = {"available": True, "code": "AFM-RUNTIME-DEPENDENCY-READY", "error": None}
    if "precompiled_forms" in records:
        records["precompiled_forms"]["scope"] = "serial_q1_steady_heat_convection_float64"
        if records["precompiled_forms"]["available"]:
            from .backends._compiled_forms import SCOPES, space_records
            # Keep the original Q1 scope and geometry_degree for older clients.
            # The plural fields describe the complete, verified catalogue.
            spaces = list(space_records())
            records["precompiled_forms"].update(
                **pack_counts, inspection="loaded" if load_kernels else "abi_and_hashes",
                scopes=list(SCOPES), ranks=1, scalar="float64", geometry_degree=1,
                geometry_degrees=sorted({item["geometry_degree"] for item in spaces}), spaces=spaces,
            )
    return records


def _execution_identity(*, runtime_version: str | None = None) -> dict[str, object]:
    """Identify the exact code and interpreter used by the current process."""

    imported_package = Path(__file__).resolve().parent
    distribution_package = None
    try:
        distribution = metadata.distribution("agentfem")
        candidate = Path(distribution.locate_file("agentfem")).resolve()
        if candidate.exists():
            distribution_package = candidate
    except metadata.PackageNotFoundError:
        pass
    path_mismatch = (
        distribution_package is not None
        and distribution_package != imported_package
    )
    source_root = _source_root(imported_package)
    source_identity = _git_identity(source_root)
    distribution_identity = _distribution_identity()
    distribution_version = (
        None
        if distribution_identity is None
        else distribution_identity.get("version")
    )
    version_mismatch = bool(
        runtime_version is not None
        and distribution_version is not None
        and str(runtime_version) != str(distribution_version)
    )
    return {
        "python_executable": sys.executable,
        "environment_prefix": sys.prefix,
        "package_within_environment": imported_package.is_relative_to(Path(sys.prefix).resolve()),
        "distribution_within_environment": (None if distribution_package is None else
            distribution_package.is_relative_to(Path(sys.prefix).resolve())),
        "working_directory": str(Path.cwd()),
        "imported_package": str(imported_package),
        "installed_distribution": (
            None if distribution_package is None else str(distribution_package)
        ),
        "runtime_version": runtime_version,
        "distribution_version": distribution_version,
        "path_mismatch": path_mismatch,
        "version_mismatch": version_mismatch,
        "distribution_mismatch": path_mismatch or version_mismatch,
        "environment_consistent": not (path_mismatch or version_mismatch),
        "mode": "source_checkout" if source_root is not None else "installed_distribution",
        "source_root": None if source_root is None else str(source_root),
        "source": source_identity,
        "distribution": distribution_identity,
        "accelerators": _native_accelerators(),
    }


def _q1_native_library(module):
    """Check the runtime ABI without importing boundary models or starting workers."""
    import ctypes

    if getattr(module, "projection_policy", None) != "scale-conditioned-margin+bernstein-gmp-v1":
        raise ImportError("Native Q1 module has an unsupported projection policy. "
                          "Rebuild the Q1 extension for this version of AgentFEM.")
    path = getattr(module, "__file__", None)
    if not path:
        raise ImportError("Native Q1 module has no library path.")
    library = ctypes.CDLL(path)
    # Older editable builds can declare the same policy but lack project_rows.
    # Compact search, indexed sweeps and refit are optional optimizations.
    for name in ("convex_q1", "winding_batch_n", "batch_boxes", "project_rows",
                 "distance_bounds", "swept_candidates"):
        if not callable(getattr(library, name, None)):
            raise ImportError(f"Native Q1 module lacks required entry point {name!r}. "
                              "Rebuild the Q1 extension for this version of AgentFEM.")
    return library


def _native_accelerators() -> dict[str, object]:
    """Probe packaged stateless extensions without starting execution workers.

    Available means loadable here, not selected by a Step or scientifically
    verified. Missing optional extensions never make the reference solver
    unavailable. Distinguish absence from loader/ABI failures for installation QA.
    """

    records = {}
    for name, module_name, entry_point in (
        ("hex_arithmetic", "agentfem._hex_native", "body_response"),
        ("hill_surface", "agentfem._hill_surface", "batch"),
        ("material_body_pipeline", "agentfem._body_pipeline", "run"),
        ("q1_geometry", "agentfem._q1_native", None),
    ):
        record = {"module": module_name, "available": False, "status": "not_built",
                  "scope": "availability only; Step identity records actual selection"}
        try:
            module = import_module(module_name)
            if entry_point is not None and not callable(getattr(module, entry_point, None)):
                raise ImportError(f"Native module lacks required entry point {entry_point!r}.")
            if name == "q1_geometry":
                _q1_native_library(module)
            record.update(available=True, status="available", path=str(module.__file__))
        except Exception as error:
            missing = isinstance(error, ModuleNotFoundError) and error.name == module_name
            record.update(status="not_built" if missing else "load_failed",
                          error={"code": "native_extension_missing" if missing else "native_extension_load_failed",
                                 "type": type(error).__name__, "message": str(error)})
        guard = getattr(sys.modules[__package__], "_native_guard", None)
        if guard is not None:
            record.update(guard.details.get(module_name, {}))
        records[name] = record
    return records


def _mpi_runtime(*, initialize: bool = True) -> dict[str, object]:
    """Describe and verify the launcher used by the active mpi4py runtime."""

    if not initialize:
        mpi = sys.modules.get("mpi4py.MPI")
        return audit_mpi_runtime(
            vendor=("unavailable", ()) if mpi is None else mpi.get_vendor(),
            rank_count=1 if mpi is None else int(mpi.COMM_WORLD.size),
        ).summary()
    return audit_mpi_runtime().summary()


def _numeric_runtime(*, initialize: bool = True) -> dict[str, object]:
    """Return the scalar and floating-point contract used by this process."""

    try:
        import numpy as np
    except Exception:
        return {
            "python_float_mantissa_bits": int(sys.float_info.mant_dig),
            "numpy_default_float": "unavailable",
            "petsc_scalar_type": "unavailable",
            "petsc_real_type": "unavailable",
            "petsc_complex": None,
        }

    petsc_scalar = "unavailable"
    petsc_real = "unavailable"
    try:
        PETSc = sys.modules.get("petsc4py.PETSc")
        if PETSc is None and initialize:
            from petsc4py import PETSc

        if PETSc is not None:
            petsc_scalar = np.dtype(PETSc.ScalarType).name
            petsc_real = np.dtype(PETSc.RealType).name
    except Exception:
        pass
    return {
        "python_float_mantissa_bits": int(sys.float_info.mant_dig),
        "numpy_default_float": np.dtype(float).name,
        "petsc_scalar_type": petsc_scalar,
        "petsc_real_type": petsc_real,
        "petsc_complex": bool(np.issubdtype(np.dtype(petsc_scalar), np.complexfloating))
        if petsc_scalar != "unavailable"
        else None,
    }


def _compiler_runtime() -> dict[str, object]:
    """Describe the native toolchain available to FFCx/CFFI JIT compilation."""

    def locate(variable: str, candidates: tuple[str, ...]) -> str | None:
        configured = os.environ.get(variable)
        if configured:
            executable = configured.split()[0]
            located = shutil.which(executable)
            if located:
                return str(Path(located).resolve())
        for candidate in candidates:
            located = shutil.which(candidate)
            if located:
                return str(Path(located).resolve())
        return None

    c_compiler = locate(
        "CC",
        ("gcc", "cc", "clang", "x86_64-conda-linux-gnu-cc"),
    )
    cxx_compiler = locate(
        "CXX",
        ("g++", "c++", "clang++", "x86_64-conda-linux-gnu-c++"),
    )
    return {
        "c_compiler": c_compiler,
        "cxx_compiler": cxx_compiler,
        "jit_ready": c_compiler is not None,
        "purpose": "compile uncached FFCx/CFFI forms",
    }


def _source_root(imported_package: Path) -> Path | None:
    """Locate a ``src``-layout checkout without assuming package-root metadata."""

    for candidate in imported_package.parents:
        if not (candidate / "pyproject.toml").is_file():
            continue
        try:
            if (candidate / "src" / "agentfem").resolve() == imported_package:
                return candidate
        except OSError:
            continue
    return None


def _git_identity(root: Path | None) -> dict[str, object] | None:
    if root is None or not (root / ".git").exists():
        return None
    try:
        commit = subprocess.run(
            ("git", "rev-parse", "HEAD"),
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ("git", "status", "--porcelain", "--untracked-files=no"),
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return {
        "schema": "agentfem.source-identity.v2",
        "commit": commit,
        "tracked_dirty": bool(status.strip()),
        "package_tree_sha256": _source_tree_digest(root / "src" / "agentfem"),
        "scientific_runtime_sha256": _source_tree_digest(
            root / "src" / "agentfem",
            excluded_subtrees=_SCIENTIFIC_RUNTIME_EXCLUSIONS,
        ),
        "scientific_runtime_exclusions": tuple(
            f"{path.as_posix()}/**" for path in _SCIENTIFIC_RUNTIME_EXCLUSIONS
        ),
    }


def _source_tree_digest(
    package_root: Path,
    *,
    excluded_subtrees: tuple[Path, ...] = (),
) -> str | None:
    """Hash selected package content without including build/cache noise.

    The default is the exact importable package tree. A caller may exclude a
    narrowly declared metadata subtree to derive a second, purpose-specific
    identity; exclusions are never implicit so widening this boundary remains
    a visible code change.
    """

    if not package_root.is_dir():
        return None
    normalized_exclusions = tuple(Path(path) for path in excluded_subtrees)

    def included(path: Path) -> bool:
        relative = path.relative_to(package_root)
        return not any(
            relative == excluded
            or relative.parts[: len(excluded.parts)] == excluded.parts
            for excluded in normalized_exclusions
        )

    checksum = sha256()
    selected = tuple(
        path
        for path in sorted(package_root.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
        and included(path)
    )
    for path in selected:
        relative = path.relative_to(package_root).as_posix().encode("utf-8")
        checksum.update(len(relative).to_bytes(8, byteorder="big"))
        checksum.update(relative)
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                checksum.update(chunk)
    return checksum.hexdigest()


def _distribution_identity() -> dict[str, object] | None:
    """Record installed-distribution evidence without inventing a wheel hash."""

    try:
        distribution = metadata.distribution("agentfem")
    except metadata.PackageNotFoundError:
        return None
    direct_url = distribution.read_text("direct_url.json")
    record = distribution.read_text("RECORD")
    parsed_url = None
    if direct_url:
        try:
            parsed_url = json.loads(direct_url)
        except json.JSONDecodeError:
            parsed_url = {"unparsed": direct_url}
    return {
        "version": distribution.version,
        "installer": distribution.read_text("INSTALLER"),
        "direct_url": parsed_url,
        "record_sha256": (
            None if record is None else sha256(record.encode("utf-8")).hexdigest()
        ),
    }


def _wsl_version() -> int | None:
    try:
        version = Path("/proc/version").read_text(encoding="utf-8").lower()
    except OSError:
        return None
    release = _platform.release().lower()
    text = f"{release}\n{version}"
    if "microsoft" not in text and "wsl" not in text:
        return None
    if "wsl2" in text or "microsoft-standard" in text:
        return 2
    return 1


def _is_wsl() -> bool:
    """Return whether the runtime is any WSL generation."""

    return _wsl_version() is not None


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


__all__ = [
    "PlatformSupport",
    "RuntimeReport",
    "current_support",
    "runtime_report",
    "support_for",
]
