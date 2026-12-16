"""Keep reusable runtime implementation out of ordinary benchmark providers."""
import ast
from importlib.util import resolve_name
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "src/agentfem/benchmarks"


def test_catalog_discovery_without_a_solver_install(tmp_path):
    import os
    import subprocess
    import sys

    subprocess.run([sys.executable, "-S", "-c", """
from agentfem import benchmarks
import sys
records = benchmarks.list_benchmarks()
assert records and benchmarks.benchmark(records[0].identifier) == records[0]
assert 'nafems_le10_3d_benchmark' in dir(benchmarks)
assert not {'numpy', 'dolfinx', 'petsc4py', 'mpi4py'}.intersection(sys.modules)
"""], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT.parents[1])},
                   check=True, timeout=20)


def test_benchmark_exports_resolve_to_their_original_objects():
    from agentfem import benchmarks
    from importlib import import_module

    for name in benchmarks.__all__:
        value = getattr(benchmarks, name)
        assert getattr(import_module(value.__module__), name) is value
    assert "power_law_creep_cylinder_stress" not in benchmarks.__all__
    assert benchmarks.power_law_creep_cylinder_stress is benchmarks.inelastic.power_law_creep_cylinder_stress


def test_reusable_physics_does_not_import_benchmark_recipes_or_answers():
    # The CLI can discover benchmarks. A constitutive law, contact operator or
    # solver must still work when that catalog and its reference data are absent.
    runtime = ROOT.parent
    failures = []
    for owner in ("constitutive", "boundary_models", "operators", "mechanics", "materials"):
        for path in (runtime / owner).rglob("*.py"):
            package = ".".join(path.parent.relative_to(runtime.parent).parts)
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    module = resolve_name("." * node.level + (node.module or ""), package)
                    names = [module, *(module + "." + item.name for item in node.names)]
                elif isinstance(node, ast.Import):
                    names = [item.name for item in node.names]
                else:
                    continue
                if any(n == "agentfem.benchmarks" or n.startswith("agentfem.benchmarks.") for n in names):
                    failures.append(f"{path.relative_to(runtime)}:{node.lineno}")
    assert not failures, "Pass model inputs to the solver; keep references in the benchmark: " + str(failures)


def test_backend_imports_are_confined_to_declared_formulation_references():
    # LEFM spells out grad(u) for its independent interaction-integral evidence.
    # Thermoelastic coupling deliberately compares against a raw mixed UFL solve.
    # Thermal cylinder uses UFL only for independent analytical fields and L2
    # comparisons. Both heat and solid are ordinary public model.step solves.
    # Frozen pre-release diagnostics replay old tool checkpoints. Do not
    # import this path from a model, a teaching project, or the mechanics core.
    exceptions = {"_draw_bend_replay.py":{"basix","ufl","dolfinx"},
                  "lefm.py": {"ufl"}, "thermal_cylinder.py": {"ufl"},
                  "thermoelastic_coupling.py": {"ufl", "basix", "dolfinx", "petsc4py"}}
    failures = []
    for path in sorted(ROOT.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imported = [item.name.split('.')[0] for item in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imported = [(node.module or '').split('.')[0]]
            else:
                continue
            for name in imported:
                if name in {'ufl', 'basix', 'dolfinx', 'petsc4py'} and name not in exceptions.get(path.relative_to(ROOT).as_posix(), set()):
                    failures.append(f"{path.name}:{node.lineno}: {name}")
    assert not failures, "Use platform APIs or document an independent reference: " + str(failures)


def test_structural_benchmarks_use_canonical_step_entry():
    failures = []
    legacy = {"finite_strain_explicit_dynamics_step", "linear_static_step",
              "nonlinear_static_step", "creep_step", "j2_step"}
    for path in sorted(ROOT.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in legacy:
                failures.append(f"{path.name}:{node.lineno}: {node.func.attr}")
    assert not failures, "Declare physics in Study and call model.step: " + str(failures)


def test_editable_projects_use_public_modeling_vocabulary():
    """An independent formulation belongs with the reference, not in an ordinary project."""
    examples = ROOT.parents[2] / "examples"
    projects = list(examples.rglob("case.py"))
    assert projects
    failures = []
    for path in projects:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
                if node.module == "agentfem":
                    names += ["agentfem." + item.name for item in node.names]
            elif isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            else:
                continue
            for name in names:
                root, *parts = name.split(".")
                if root in {"dolfinx", "ufl", "basix", "petsc4py"} or (
                    root == "agentfem" and any(part.startswith("_") for part in parts)
                ):
                    failures.append(f"{path.relative_to(examples)}:{node.lineno}: {name}")
    assert not failures, "Use public APIs or document an independent reference: " + str(failures)
