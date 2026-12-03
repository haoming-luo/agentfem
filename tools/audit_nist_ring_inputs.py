"""Input-only diagnostics for the 2005 steel ring; no measured gap in solver inputs."""
import json
import numpy as np
from verify_nist_split_ring import _section, intact_mid_profile, shell_opening


def gauge_matrix(depth, width):
    """Illustrative uniform depth response, truncated and renormalized at skins.

    The actual neutron instrument response is NOT known to be a boxcar.
    Columns represent piecewise linear stress interpolants on measurement knots.
    """
    depth = np.asarray(depth, dtype=float)
    if width <= 0 or depth.ndim != 1 or len(depth)<2 or np.any(np.diff(depth)<=0):
        raise ValueError("Expected increasing scan depths and a positive gauge width.")
    result = []
    for d in depth:
        left, right = max(depth[0],d-width/2), min(depth[-1],d+width/2)
        x = np.r_[left, depth[(depth>left)&(depth<right)], right]
        result.append([np.sum(np.diff(x)*(y[:-1]+y[1:])/2)/(right-left)
                       for y in [np.interp(x,depth,col) for col in np.eye(len(depth))]])
    return np.array(result)


def audit():
    x, s = intact_mid_profile()
    t, r, E = 2.8, 51.4, 205000.
    _, nm = _section(x,s,t,r-t/2,E)
    gaps = shell_opening(128,t,r,E,nm[1],report_surfaces=True)
    G = gauge_matrix(x,.5)
    reconstructed = np.linalg.solve(G,s)
    _, alternative = _section(x,reconstructed,t,r-t/2,E)
    def integrate(lo,hi):
        edges = np.unique(np.clip(np.r_[lo,x,hi],lo,hi))
        xi,w = np.polynomial.legendre.leggauss(3)
        return sum((b-a)/2*np.dot(w,np.interp(y,x,s)*(t/2-y))
                   for a,b in zip(edges[:-1],edges[1:])
                   for y in [(a+b)/2+(b-a)*xi/2])
    halves = [integrate(0,t/2),integrate(t/2,t)]
    assert np.isclose(sum(halves),nm[1])
    assert np.allclose(G@np.ones(len(x)),1) and np.allclose(G@reconstructed,s)
    np.testing.assert_allclose(G@x,(np.maximum(x[0],x-.25)+np.minimum(x[-1],x+.25))/2)
    # The elastic shell is linear in applied cut moment: exact superposition
    # for the same stiffness, BC and observable. Do not combine alternatives
    # to select a geometry/kernel matching the experimental gap.
    # Tool-based scenarios, NOT specimen dimensions or confidence limits:
    # inner face at 100 mm punch OD vs outer face at 110 mm die ID.
    radii = [50.+t/2,55.-t/2]
    radius_only = {str(R):shell_opening(128,t,R,E,nm[1]) for R in radii}
    thickness_only = {}
    for wall in (2.70,2.80,2.95):
        _, loads = _section(x,s,wall,r-wall/2,E)
        thickness_only[str(wall)] = shell_opening(128,wall,r,E,loads[1])
    # Virtual work: integrate [R(1+cos(theta))]^2/EI and cos(theta)^2/EA
    # around the open circumference under a unit tangential end-force pair.
    beam_force_compliance = 3*np.pi*r**3/(E*t**3/12) + np.pi*r/(E*t)
    cf = {str(n):shell_opening(n,t,r,E,0.,cut_force=1.) for n in (32,64,128)}
    np.testing.assert_allclose(cf["128"],beam_force_compliance,rtol=.001)
    combined = shell_opening(128,t,r,E,nm[1],cut_force=nm[0])
    np.testing.assert_allclose(combined,gaps["mid"]+nm[0]*cf["128"],rtol=1e-7)
    # Approximate visual reads of Fig 5(a), 6(a), in nominal 0.4 mm steps.
    # Unit-width slices, NOT full-width section resultants or new predictions.
    profiles = {
        "0":[15,55,45,90,75,-20,-205,-225],
        "45_TD":[45,70,60,65,65,-45,-230,-205],
        "90":[20,50,65,90,95,20,-190,-185],
        "135_RD":[30,105,120,120,95,-15,-225,-160],
        "180":[-20,45,95,95,110,25,-205,-200],
    }
    azimuths = {}
    for az, profile in profiles.items():
        _, (force,moment) = _section(x,profile,t,r-t/2,E)
        azimuths[az] = dict(force_N_per_mm=force,moment_N=moment,
                            moment_only_gap_mm=gaps["mid"]*moment/nm[1])
    return dict(force_per_width_N_per_mm=nm[0],moment_per_width_N=nm[1],
        cut_force_diagnostic=dict(beam_compliance=beam_force_compliance,
            shell_compliance=cf,unbalanced_profile_scenario_mm=combined),
        digitized_azimuth_diagnostics=azimuths,
        outer_inner_half_moments_N=halves, lip_gaps_mm=gaps,
        end_gauge_quarters_moments_N=[integrate(0,.25),integrate(t-.25,t)],
        hypothetical_boxcar=dict(width_mm=.5,condition_number=np.linalg.cond(G),
            moment_per_width_N=alternative[1],mid_gap_mm=gaps["mid"]*alternative[1]/nm[1]),
        radius_only_mm=radius_only, thickness_only_mm=thickness_only,
        classical_beam_linear_gap_mm=2*np.pi*r**2*nm[1]/(E*t**3/12))


if __name__ == "__main__":
    print(json.dumps(audit(),indent=2))
