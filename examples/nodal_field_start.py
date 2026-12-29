# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""A model trained on an intact square supplies a guess, never a hole solution."""

import argparse
from hashlib import sha256
from pathlib import Path

import dolfinx
import gmsh
import numpy as np
import petsc4py
import ufl
from mpi4py import MPI

import agentfem
from agentfem import (
    constitutive,
    fields,
    learning,
    mesh,
    models,
    results,
    solvers,
    studies,
)
from agentfem.provenance import (
    content_fingerprint,
    scientific_input_manifest,
    verify_manifest,
)

OPTIONS = solvers.LinearSolverOptions(
    ksp_type="cg", pc_type="jacobi", rtol=1e-10, atol=1e-12, max_it=2000
)


def grid(kind):
    if kind not in {"training", "remesh", "perforated"}:
        raise ValueError(f"Unknown mesh: {kind}")
    if kind == "perforated":
        spec = {
            "type": "square_with_hole",
            "geometry_params": {
                "inner_hole": {"type": "circle", "center": (0.5, 0.5), "radius": 0.18}
            },
        }
        return mesh.from_spec(spec, resolution=24, comm=MPI.COMM_SELF).domain
    n = 12 if kind == "training" else 21
    domain = mesh.rectangle(
        (0.0, 0.0), (1.0, 1.0), (n, n), cell_type="triangle", comm=MPI.COMM_SELF
    )
    if kind == "remesh":
        xy = domain.geometry.x[:, :2]
        interior = np.all((xy > 0) & (xy < 1), axis=1)
        xy[interior] += np.random.default_rng(21).uniform(
            -0.15 / n, 0.15 / n, (interior.sum(), 2)
        )
    return domain


def make_step(domain, q):
    model = models.create(study=studies.steady_heat_transfer(dimension=2), mesh=domain)
    temperature = model.field(fields.temperature(domain, degree=2))
    model.material(
        constitutive.thermoelastic(
            name="plate",
            young=1e6,
            poisson=0.3,
            density=1.0,
            thermal_expansion=1.0e-5,
            conductivity=10.0,
            specific_heat=500.0,
            reference_temperature=300.0,
        )
    )
    left = mesh.boundary(domain, lambda x: np.isclose(x[0], 0.0), name="left", tag=1)
    model.prescribed_temperature(temperature, 0.0, on=left)
    model.heat_source(q)
    return model.step(target=temperature, solver_options=OPTIONS), temperature


def bridge(field):
    return learning.nodal_output(field, name="rise", unit="K", coordinate_unit="m")


def train():
    domain = grid("training")
    snapshots = []
    encoding = None
    for q in (20.0, 100.0):
        step, T = make_step(domain, q)
        step.solve(start=solvers.LinearStart())
        nodes = bridge(T)
        if encoding is not None and encoding != nodes.encoding.summary():
            raise RuntimeError("Snapshot layouts disagree.")
        encoding = nodes.encoding.summary()
        snapshots.append(nodes.sample())
    low, high = snapshots
    signature = learning.FieldSignature(
        inputs=(learning.FieldEncoding("q", "input", "W/m^3", shape=()),),
        outputs=(nodes.encoding,),
        layout="intact-square:steady-heat:rise:v2",
    )
    revision = scientific_input_manifest(
        {"q": [20.0, 100.0], "samples": snapshots}, label="linear-interpolation.v1"
    )
    if not revision["complete"]:
        raise ValueError("Incomplete source identity.")

    def predict(query):
        t = (query["q"][:, None, None] - 20.0) / 80.0
        return {"rise": low + (high - low) * t}

    model = signature.bind(
        predict, signature=signature, revision=revision["fingerprint"]
    )
    return model, nodes, domain


def relative(field, reference):
    diff = field - reference
    denominator = results.integral(reference**2, comm=MPI.COMM_SELF)
    if not denominator > 0 or not np.isfinite(denominator):
        raise ValueError("Invalid reference norm.")
    return float(np.sqrt(results.integral(diff**2, comm=MPI.COMM_SELF) / denominator))


def compare(model, nodes, source_domain, kind):
    q = 57.0
    request = {"q": [q]}

    def within_training(p):
        return 20.0 <= p["q"][0] <= 100.0

    # Each target has the same load but not necessarily the same domain.
    has_hole = kind == "perforated"
    domain = source_domain if kind == "fixed" else grid(kind)

    def eligible(p):
        return kind in {"fixed", "remesh"} and within_training(p)

    try:
        source = nodes.predict(model, request, domain=eligible)
    except learning.OutOfDomainError:
        if not has_hole:
            raise
        # Explicit alternative request: predict on the intact square first.
        # Its restriction is only an initial guess for a *different* problem.
        source = nodes.predict(model, request, domain=within_training)
        eligibility = "outside_topology"
    else:
        eligibility = "intact_square"
    step, T = make_step(domain, q)
    transfer = fields.nodal_transfer(source, target=T)
    if transfer.summary()["source_layout"] != nodes.encoding.metadata["nodal_layout"]:
        raise ValueError("The seed does not use the declared nodal layout.")
    seed = transfer.apply()
    if has_hole:
        try:
            fields.nodal_transfer(seed, target=source)
        except ValueError as exc:
            if "outside" not in str(exc):
                raise
        else:
            raise AssertionError("A hole must not be silently filled by extrapolation.")

    cold = step.solve_result(start=solvers.LinearStart())
    # The solver reuses its destination. Keep the comparison independent.
    baseline = fields.wrap(T.value).copy(name="cold")
    result = step.solve_result(start=solvers.LinearStart(seed, source=model.model_id))

    def checked(run):
        return run.metadata["step"]["problem"]["linear_lifecycle"]["checked_solve"]

    area = results.integral(
        ufl.as_ufl(1.0), measure=ufl.dx(domain=domain), comm=domain.comm
    )
    reaction = step.problem.reaction_field().x.array
    support = np.isclose(T.space.tabulate_dof_coordinates()[:, 0], 0.0)
    imbalance = abs(float(reaction[support].sum()) + q * area) / (q * area)
    metrics = {
        "final_vs_cold": relative(T.value, baseline.value),
        "seed_vs_cold": relative(seed.value, baseline.value),
        "imbalance": imbalance,
    }
    if not has_hole:
        x = ufl.SpatialCoordinate(domain)[0]
        exact = q * x * (2.0 - x) / 20.0
        for name, field in (
            ("cold", baseline.value),
            ("seed", seed.value),
            ("final", T.value),
        ):
            metrics[name + "_vs_exact"] = relative(field, exact)
    for name, value in metrics.items():
        if not np.isfinite(value) or (
            not (has_hole and name == "seed_vs_cold") and value > 1e-7
        ):
            raise ArithmeticError(f"{kind} {name}: {value}")
    return {
        "case": kind,
        "seed_request_id": model.signature.request_id(request),
        "request_id": content_fingerprint(
            {
                "target": transfer.summary()["target_layout"],
                "q": q,
                "case": kind,
                "physics": "k10:insulated:zero-left:v1",
            }
        ),
        "q_W_m3": q,
        "area_m2": area,
        "source": "finite_element",
        "direct_eligibility": eligibility,
        "transfer": transfer.summary(),
        "cold": checked(cold),
        "seeded": checked(result),
        "relative": metrics,
    }


def run():
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("This fixed-layout model expects one rank.")
    model, nodes, domain = train()
    reports = [
        compare(model, nodes, domain, k) for k in ("fixed", "remesh", "perforated")
    ]
    return results.SimulationResult(
        "nodal-transfer",
        metadata={
            "model_id": model.model_id,
            "training_signature": model.signature.summary(),
            "model_revision": model.revision,
            "solver": OPTIONS.summary(),
            "versions": {
                module.__name__: module.__version__
                for module in (agentfem, dolfinx, gmsh, petsc4py, np)
            },
            "source_digest": sha256(Path(__file__).read_bytes()).hexdigest(),
            "cases": reports,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    if path.exists():
        raise FileExistsError(path)
    result = run()
    result.write_manifest(path)
    if not verify_manifest(path).verified:
        raise RuntimeError("Result integrity check failed.")
    for row in result.metadata["cases"]:
        print(row["case"], row["direct_eligibility"], row["relative"])
