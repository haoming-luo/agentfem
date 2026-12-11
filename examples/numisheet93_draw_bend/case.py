"""Press a steel half-strip between rounded tools, then unload and measure springback."""
import argparse
from pathlib import Path

from agentfem import project
from agentfem.benchmarks.numisheet93 import solve_draw_bend


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", type=float, metavar="MM", help="Stop before unloading.")
    parser.add_argument("--resume", type=Path, metavar="CHECKPOINT")
    args = parser.parse_args()
    run = project.current_run(project_root=root)
    result = solve_draw_bend(
        run, steel_table=root/"steel.csv", thickness_mm=0.78, layers=5,
        holder_force_N=175.0, stroke_mm=70.0, unload=True,
        until_mm=args.until, resume=args.resume,
    )
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
