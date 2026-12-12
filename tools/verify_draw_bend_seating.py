"""Command-line entry for the installed draw_bend_driver benchmark."""
import argparse
from pathlib import Path
from agentfem.benchmarks.numisheet93 import _check_profile, _hardening_input
from agentfem.benchmarks._draw_bend_replay import full_mesh, path_identity, run as _advance, strip_mesh


def run(deck, **options):
    if options.pop("timings",False):
        if __package__:
            from ._draw_bend_profile import DrawBendProfile
        else:
            from _draw_bend_profile import DrawBendProfile
        with DrawBendProfile() as probe:
            return _advance(_hardening_input(deck),timing_probe=probe,**options)
    return _advance(_hardening_input(deck), **options)

__all__ = ["full_mesh","path_identity","run","strip_mesh"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deck",type=Path)
    parser.add_argument("--seat-only",action="store_true",help="Stop after the 0.014 mm seating check.")
    parser.add_argument("--slip-stiffness",type=float,help="Enable Coulomb friction with this elastic slip stiffness (MPa/mm).")
    parser.add_argument("--punch-stations",type=float,nargs="+",default=[.3,.65],metavar="MM")
    parser.add_argument("--seating-increments",type=int,default=1)
    parser.add_argument("--holder-increments",type=int,default=1)
    parser.add_argument("--refine-shoulder",action="store_true",help="Bisect strip intervals between x=20 and 33 mm for a mesh check.")
    parser.add_argument("--released-profile",type=Path,help="Remove tools after the final station and save the released mid-surface edges (mm).")
    parser.add_argument("--full-stroke",action="store_true",help="Use the 70 mm stroke and a mesh resolving the flange measurement windows.")
    pitches=parser.add_mutually_exclusive_group()
    pitches.add_argument("--reference-pitch",dest="reference_pitch",action="store_true",help="Use the source deck's uniform 1 mm pitch (default on a fresh full-stroke case).")
    pitches.add_argument("--legacy-mesh",dest="reference_pitch",action="store_false",help="Reproduce the historical coarse mesh instead of the source pitch.")
    parser.set_defaults(reference_pitch=None)
    parser.add_argument("--timings",action="store_true",help="Report nested holder, shell and material wall times.")
    parser.add_argument("--coupled-holder",action="store_true",help="Test a joint sheet/tool equilibrium after the first accepted advance.")
    parser.add_argument("--audit-steps",action="store_true",help="Compare every stroke checkpoint, including the cold restart increment.")
    parser.add_argument("--reference-normal",action="store_true",help="Use the original transverse initial guess for comparison.")
    parser.add_argument("--stop-after",type=float,help="End a full-stroke timing probe at this accepted station without unloading.")
    parser.add_argument("--checkpoint-dir",type=Path,help="New output directory for accepted shell and tool histories.")
    parser.add_argument("--restart",type=Path,help="Resume an accepted stroke checkpoint with the same inputs.")
    args = parser.parse_args()
    run(args.deck,check_profile=_check_profile,seat_only=args.seat_only,slip_stiffness=args.slip_stiffness,
        punch_stations=args.punch_stations,seating_increments=args.seating_increments,
        holder_increments=args.holder_increments,refine_shoulder=args.refine_shoulder,
        released_profile=args.released_profile,full_stroke=args.full_stroke,checkpoint_dir=args.checkpoint_dir,
        restart=args.restart,timings=args.timings,stop_after=args.stop_after,coupled_holder=args.coupled_holder,
        audit_steps=args.audit_steps,reference_normal=args.reference_normal,reference_pitch=args.reference_pitch)
