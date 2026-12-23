"""Operate a core-only reference review. Only 'submit' may start a solve."""

import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import learning
from problem import DEFAULT_HOT, exact, request, signature


def screen(hot):
    # An example fit for 350 K. The target project never receives this predictor.
    model = signature.bind(
        lambda q: {"temperature": np.tile(exact(350.0), (len(q["hot"]), 1))},
        revision="constant-350K:v1",
        signature=signature,
    )
    return learning.route_fields(
        request(hot),
        model=model,
        domain=lambda q: q["hot"][0] == 350.0,
        check=lambda q, y: np.allclose(y["temperature"], exact(q["hot"][0])),
        policy_id="slab:linear-1e-7K:v1",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("plan", "submit", "recover", "fetch", "inspect")
    )
    parser.add_argument(
        "workspace", type=Path, help="A local folder outside this example"
    )
    parser.add_argument("--hot", type=float, default=DEFAULT_HOT)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    work = args.workspace.resolve()
    if work.is_relative_to(source):
        raise ValueError("Use a separate working folder.")
    inputs = {"arguments": ("--hot", str(args.hot)), "assets": ("problem.py",)}
    plan = work / "plan.json"
    ledger = work / "reviews.sqlite"
    if args.action in {"plan", "submit"}:
        answer = screen(args.hot)
        if answer.status != "deferred":
            print(json.dumps(answer.summary()))
            return
        job = learning.FieldReviews.plan(answer, source, **inputs)
        if args.action == "plan":
            print(json.dumps(job.summary()))
            return
        work.mkdir(parents=True)
        # One case per example workspace. Restart using 'recover', not 'submit'.
        book = learning.FieldReviews.create(ledger, calls=1)
        with plan.open("x", encoding="utf-8") as stream:
            json.dump({"job": job.summary(), "ledger": book.ledger_id}, stream)
    else:
        saved = json.loads(plan.read_bytes())
        if not saved["ledger"]:
            raise ValueError("Missing original review ledger identity.")
        job = learning.FieldReviews.restore(saved["job"], source, **inputs)
        book = learning.FieldReviews(ledger, calls=1, expected_ledger=saved["ledger"])
    target = work / "jobs"
    if args.action in {"submit", "recover"}:
        record = book.submit(job, target=target, authorize=args.action == "submit")
    elif args.action == "fetch":
        record = {"directory": str(book.fetch(job, target=target))}
    else:

        def accept(record, _folder):
            values = {item["name"]: item for item in record["quantity_records"]}
            return all(
                values[f"T_{i}"]["unit"] == "K"
                and abs(values[f"T_{i}"]["value"] - t) <= 1e-7
                for i, t in enumerate(exact(args.hot))
            )

        record = book.inspect(job, check=accept)
    print(json.dumps({**record, "remaining": book.remaining}))
    if args.action == "inspect" and not record["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
