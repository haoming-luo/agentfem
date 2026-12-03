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
    return dict(force_per_width_N_per_mm=nm[0],moment_per_width_N=nm[1],
        outer_inner_half_moments_N=halves, lip_gaps_mm=gaps,
        end_gauge_quarters_moments_N=[integrate(0,.25),integrate(t-.25,t)],
        hypothetical_boxcar=dict(width_mm=.5,condition_number=np.linalg.cond(G),
            moment_per_width_N=alternative[1],mid_gap_mm=gaps["mid"]*alternative[1]/nm[1]),
        radius_only_mm=radius_only, thickness_only_mm=thickness_only,
        classical_beam_linear_gap_mm=2*np.pi*r**2*nm[1]/(E*t**3/12))


if __name__ == "__main__":
    print(json.dumps(audit(),indent=2))
