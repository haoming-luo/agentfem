# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Export a self-contained, synthetic CUDA check without a customer project."""

import argparse
import json
from pathlib import Path
from string import Template


HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1] / "src" / "agentfem"
# Keep this an explicit allowlist. Never collect a checkout, environment or run.
SHARED = (
    "dependencies.py", "_contact_path_guard.py",
    "time/_explicit_arrays.py", "boundary_models/contact_response.py",
    "boundary_models/rigid.py", "constitutive/plasticity.py", "constitutive/_j2_batch.py",
)
MODULES = (*SHARED, "_cohesive_arrays.py")
SOLID_MODULES = (
    *SHARED, "mechanics/_resident_assembly.py",
    "boundary_models/_resident_friction.py", "boundary_models/_resident_search.py",
    "materials/properties.py", "constitutive/user_material.py",
    "constitutive/viscoelasticity.py", "time/_resident_state.py", "constitutive/_resident_material.py",
    "elements/_resident_elements.py", "time/_cuda_step.py", "elements/_local_assembly.py", "mechanics/_resident_solid.py",
    "boundary_models/_resident_projection.py", "boundary_models/_triangle_arrays.py", "boundary_models/_resident_contact.py",
)
OPERATOR_MODULES = (*SOLID_MODULES, "elements/_hex_validity.py", "constitutive/_device_batch.py",
                    "backends/_form_pack.py", "backends/_cudss.py",
                    "backends/_serial_factor.py", "backends/_local_lu.py")
OPERATOR_INTRO = """# AgentFEM | FP64 operators
Use a fresh single-rank NVIDIA session with CUDA PyTorch, NumPy, SciPy,
fenics-basix, mpi4py, nvmath-python and the compatible cuDSS runtime.
Covers two bulk laws, Hex8 assembly, two simultaneous bilinear contacts,
restored device history, compact J2 tangents, nonsymmetric sparse solves,
plane-stress tension, exact factor reuse and failure invalidation.
This notebook does not install packages or qualify the full Newton procedure.

AgentFEM contributors, Apache-2.0.
"""
SOLID_INTRO = """# AgentFEM | 3D impact on shared nodes
Select a free NVIDIA T4 runtime with NumPy, SciPy and CUDA-enabled PyTorch.
Run the cell once. Save agentfem-solid.json, then disconnect the runtime.

Two nonmatching tetrahedral bodies collide and separate. The device advances
112 steps with J2 plasticity, frictionless moving faces and nodal assembly.
Eager and CUDA Graph paths share one increment. Timings include contact planning,
setup, transfer, graph capture where requested, integration and readback.
Also checks moving supports, restart, regional J2 and Maxwell histories,
and simultaneous triangle and bilinear contact in FP64. All inputs are
synthetic. No package installation, external materials or project files.

AgentFEM contributors, Apache-2.0.
"""
INTRO = """# AgentFEM | FP64 explicit impact
Use a fresh NVIDIA runtime with NumPy and CUDA-enabled PyTorch. For a free
run in Colab, select T4 only if available on the free tier. Run all cells,
download agentfem-impact.json, then disconnect the runtime.

Two synthetic batches test cohesive damage, impact, plasticity and release.
The timing includes setup and readback over 224 steps. The comparison is
against NumPy on the same host. It excludes general surface search, external
materials, mesh I/O and the full solver. No downloads or installation.

AgentFEM contributors, Apache-2.0.
"""
SETUP = Template("""import hashlib, json, sys, tempfile
from pathlib import Path
from statistics import median
import torch

if not __debug__:
    raise RuntimeError("Qualification requires Python assertions. Disable optimized mode.")
if not torch.version.cuda or not torch.cuda.is_available():
    raise RuntimeError("A CUDA GPU is required. No CPU fallback.")
if "agentfem" in sys.modules or "${driver}" in sys.modules:
    raise RuntimeError("Start with a fresh runtime.")
""")
LOOP = Template("""        for size in ${sizes}:
            r = qualify(size, 3, "cuda")
            reports.append(r)
            print(r["cells"], "cells, CPU/GPU ms", median(r["numpy_ms"]), median(r["target_ms"]),
                  "speedup", r["speedup"], "max abs", max(r["numpy_max_abs"].values()), flush=True)
            if "graph_ms" in r:
                print("graph ms", median(r["graph_ms"]), "vs tensor CPU", r["graph_vs_tensor"],
                      "vs eager CUDA", r["graph_vs_eager"], flush=True)""")
RUN = Template("""
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    package = root / "agentfem"
    package.mkdir()
    (package / "__init__.py").touch()
    for name, source in sources.items():
        dst = (root if name == "${driver}.py" else package) / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(source, encoding="utf-8")
    sys.path.insert(0, directory)
    try:
        from ${driver} import qualify
        reports = []
        print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
$work
    finally:
        sys.path.remove(directory)

hashes = {name: hashlib.sha256(source.encode()).hexdigest() for name, source in sources.items()}
with Path("${filename}").open("x", encoding="utf-8") as output:
    json.dump(dict(results=reports, source_sha256=hashes), output, indent=2, allow_nan=False)
print("AFM_DONE", "Saved ${filename}")
""")


def notebook(*, solid=False, operators=False):
    if solid and operators:
        raise ValueError("Choose one notebook.")
    if operators:
        modules, intro = OPERATOR_MODULES, OPERATOR_INTRO
        context = dict(driver="verify_gpu_operators", filename="agentfem-operators.json",
                       work="        reports.append(qualify())")
    else:
        modules, intro = (SOLID_MODULES, SOLID_INTRO) if solid else (MODULES, INTRO)
        context = dict(driver="verify_resident_solid" if solid else "verify_coupled_explicit",
                       work=LOOP.substitute(sizes=(12, 40, 64) if solid else (1025, 8192)),
                       filename="agentfem-solid.json" if solid else "agentfem-impact.json")
    sources = {name: (PACKAGE / name).read_text(encoding="utf-8") for name in modules}
    check = HERE / (context["driver"] + ".py")
    sources[check.name] = check.read_text(encoding="utf-8")
    literal = json.dumps(sources, indent=2, ensure_ascii=False)
    code = SETUP.substitute(context) + "sources = " + literal + "\n" + RUN.substitute(context)
    compile(code, "impact-notebook", "exec")
    return dict(nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python")
    ), cells=[
        dict(cell_type="markdown", id="overview", metadata={}, source=intro.splitlines(True)),
        dict(cell_type="code", id="qualify", execution_count=None, metadata={}, outputs=[],
             source=code.splitlines(True)),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--solid", action="store_true", help="Use coupled 3D contact and assembly.")
    parser.add_argument("--operators", action="store_true", help="Use the FP64 operator controls.")
    args = parser.parse_args()
    payload = notebook(solid=args.solid, operators=args.operators)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(payload, output, indent=1, ensure_ascii=False)
