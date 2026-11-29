# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Plot retained numerical acceptance records; never rerun or fit a solver."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np


def plot_cycles(evidence, output):
    """Render measured refinement; do not synthesize a response trajectory."""
    record = ET.parse(evidence / "2026-11-30-thermal-cycles-refined.xml")
    if any(True for _ in record.iter("failure")) or any(True for _ in record.iter("error")):
        raise ValueError("Thermal-cycle evidence must pass before plotting acceptance.")
    properties = {item.attrib["name"]: item.attrib["value"] for item in record.iter("property")}
    errors = np.asarray(json.loads(properties["temperature_stress_damage_errors_64_128_256_512"]))
    if errors.shape != (4, 3) or not np.isfinite(errors).all() or np.any(errors <= 0.):
        raise ValueError("Expected four measured positive refinement errors for three quantities.")
    if np.any(errors[-1] >= [.01, .01, .05]):
        raise ValueError("Frozen cycle gates are not satisfied.")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": "#263746", "axes.labelcolor": "#263746",
                         "axes.grid": True, "grid.alpha": .17}):
        fig, axes = plt.subplots(1, 2, figsize=(10., 4.3), layout="constrained")
        counts = [64, 128, 256, 512]
        axes[0].loglog(counts, 100.*errors[:, 0], "o-", color="#285A83", label="Temperature / 50 K")
        axes[0].loglog(counts, 100.*errors[:, 1], "s-", color="#B24C70", label="Stress / 100 MPa")
        axes[0].axhline(1., color="#77818A", ls="--", label="1% gate")
        axes[0].set(title="A   Heating–cooling · field histories", ylabel="Maximum normalized error (%)")
        axes[1].loglog(counts, 100.*errors[:, 2], "o-", color="#397E74", label="Same-point creep damage")
        axes[1].axhline(5., color="#77818A", ls="--", label="5% gate")
        axes[1].set(title="B   Accepted history · life integration", ylabel="Relative damage error (%)")
        for axis in axes:
            axis.set(xticks=counts, xticklabels=[str(n) for n in counts], xlabel="Heat and creep time windows")
            axis.xaxis.set_minor_locator(NullLocator())
            axis.legend(frameon=False, fontsize=9)
        fig.suptitle("AgentFEM · thermal-cycle verification", fontsize=16, weight="semibold")
        fig.supxlabel("Two solved heating–cooling cycles · independent ODE and damage integral · synthetic material", fontsize=9)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=220, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("evidence/creep"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--study", choices=("first-batch", "thermal-cycles"), default="first-batch")
    args = parser.parse_args()
    if args.study == "thermal-cycles":
        plot_cycles(args.evidence, args.output)
        return
    sphere = json.loads((args.evidence / "2026-11-29-thermal-sphere-final-assessment.json").read_text())
    cylinder = json.loads((args.evidence / "2026-11-29-cylinder-reviewed-transient.json").read_text())
    if not sphere["acceptable"] or not cylinder["acceptable"]:
        raise ValueError("Only accepted records can produce this acceptance figure.")
    xml = ET.parse(args.evidence / "2026-11-29-installed-transient-heat.xml")
    if any(True for _ in xml.iter("failure")) or any(True for _ in xml.iter("error")):
        raise ValueError("The installed thermal-history record contains a failure.")
    properties = {item.attrib["name"]: item.attrib["value"] for item in xml.iter("property")}
    errors = json.loads(properties["relative_creep_errors_32_64_128_256"])
    blue, rose, green = "#285A83", "#B24C70", "#397E74"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#263746", "text.color": "#263746",
                         "axes.titleweight": "semibold", "axes.grid": True,
                         "grid.alpha": .18, "grid.linewidth": .6})
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.4), layout="constrained")
    a, b, c, d = axes.flat
    values = cylinder["comparison"]["elastic_strain_energy_N_mm"]["max_error_normalized_by_reference_peak"]
    a.plot([1, 2, 3], np.asarray(values)*100., "o-", color=blue, lw=1.8)
    a.axhline(.5, color=rose, ls="--", lw=1.2, label="0.5% acceptance gate")
    a.set(xticks=[1, 2, 3], xticklabels=["5e−4", "1.25e−4", "3.125e−5"],
          xlabel="Creep integration tolerance", ylabel="Peak-normalized history difference (%)",
          title="A   Thick cylinder · transient energy")
    a.legend(frameon=False, fontsize=9)
    radius = np.asarray([205., 350., 495.])
    keys = [f"mises_{r}_MPa" for r in radius]
    b.plot(radius, [sphere["reference"][k] for k in keys], "x", color=rose,
           ms=8, mew=1.8, label="Published NAFEMS reference")
    b.plot(radius, [sphere["tight"][k] for k in keys], "o-", color=blue,
           ms=4, lw=1.2, label="AgentFEM · tighter time integration")
    b.set(xlabel="Radius (mm)", ylabel="Equivalent stress (MPa)",
          title="B   Heated sphere · published endpoints")
    b.legend(frameon=False, fontsize=9)
    c.loglog([32, 64, 128, 256], np.asarray(errors)*100., "o-", color=blue, lw=1.8)
    c.axhline(.5, color=rose, ls="--", lw=1.2, label="0.5% acceptance gate")
    c.set(xticks=[32, 64, 128, 256], xticklabels=["32", "64", "128", "256"],
          xlabel="Accepted creep increments", ylabel="Relative final creep strain error (%)",
          title="C   Temperature ramp · creep convergence")
    c.xaxis.set_minor_locator(NullLocator())
    c.legend(frameon=False, fontsize=9)
    changes = [max(sphere["relative_spatial_change"].values()),
               max(sphere["additional_checks"]["angular"]["relative_change_from_fine"].values()),
               max(sphere["relative_temporal_change"].values())]
    bars = d.barh(["Radial mesh", "Angular mesh", "Time integration"], np.asarray(changes)*100.,
                  color=[blue, green, "#789DB5"], height=.5)
    d.axvline(1., color=rose, ls="--", lw=1.2, label="1% refinement gate")
    for bar, value in zip(bars, changes):
        d.text(bar.get_width()+.025, bar.get_y()+bar.get_height()/2., f"{value*100.:.4f}%", va="center")
    d.set(xlabel="Maximum change across five observables (%)", xlim=(0, 1.18),
          title="D   Heated sphere · refinement")
    d.legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("AgentFEM · high-temperature numerical verification", fontsize=17, weight="semibold")
    fig.supxlabel("Analytical / published-reference verification and self-refinement · no P92 fitting", fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
