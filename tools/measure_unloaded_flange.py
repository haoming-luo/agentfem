"""Command-line entry for the installed draw_bend_flange benchmark."""
import argparse
import json
import numpy as np
from agentfem.benchmarks._draw_bend_flange import measure, measure_draw_bend_edges

__all__ = ["measure","measure_draw_bend_edges"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Selected ordered flange stations, columns x,z")
    parser.add_argument("--draw-bend-edges",action="store_true",
                        help="Measure both frozen windows on both edges of the full released draw-bend profile.")
    args = parser.parse_args()
    data = np.genfromtxt(args.csv, delimiter=",", names=True, ndmin=1)
    print(json.dumps(measure_draw_bend_edges(data) if args.draw_bend_edges else
                     measure(np.column_stack((data["x"], data["z"]))), indent=2))
