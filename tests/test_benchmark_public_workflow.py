"""Keep reusable runtime implementation out of ordinary benchmark providers."""
import ast
from importlib.util import resolve_name
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "src/agentfem/benchmarks"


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
