// SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "_q4_element.h"
#include "_q4_projection.h"
#include <vector>

namespace afm_q4 {
struct Slip {
    Vec shear{}, normal{};
    double clearance=0;
};
struct ContactReport {
    Vec force{}, moment{}, position{};
    double active=0, penetration=0, friction=0, tool_work=0, damping=0, spring=0;
    double separation_release=0;
};

struct Tool {
    Surface surface;
    std::vector<Track> queries;
    double penalty, kt, mu, side, damping, limit, gauge;
    bool update_thickness;

    Tool(const double* triangles, int nt, size_t nodes, double thickness, const double* a)
      : surface(triangles,nt,thickness,a[7],a[8]),queries(nodes),
        penalty(a[0]),kt(a[1]),mu(a[2]),side(a[3]),damping(a[4]),limit(a[5]),
        gauge(thickness),update_thickness(a[6]!=0) {}

    // A zero normal marks a query beyond the bounded search or outside
    // the open rim. Distinguish this from a point just touching at t=0.
    Slip initial(size_t i, Vec x, Vec position, double contact_gauge) {
        double gap;
        Vec n;
        const double radius=.5*contact_gauge;
        if (!surface.closest(queries[i],x-position,radius+limit,gap,n)) return {};
        return {{},n,gap-radius};
    }

    // Nodal collocation: rounded nodal envelope for gap, director offset
    // for relative slip and its conjugate friction couple. No old forces
    // may be reused across separation or a failed increment.
    void add(size_t i, const Point& p, double reference, double mass, double contact_gauge,
             Dof velocity,
             Dof& load, Vec speed, double dt, const Slip& old, Slip& next, ContactReport& report) {
        const double radius=.5*(update_thickness ? gauge*reference/p.area : contact_gauge);
        const Vec relative=velocity.x-speed;
        if (!(sq(relative)*(dt*dt)<limit*limit))
            throw std::runtime_error("Relative nodal motion exceeds contact envelope; reduce dt.");
        double gap;
        Vec n;
        // A negative gap can be farther behind the tool than the new
        // radius, especially after thinning. Its old unsigned distance
        // behind the face is bounded by the old penetration. Include
        // a full motion bound to catch excess penetration, not release.
        const double search=std::max(radius,-old.clearance)+limit;
        const bool found=surface.closest(queries[i],p.x-report.position,search,gap,n);
        next=found ? Slip{{},n,gap-radius} : Slip{};
        if (!found || gap>=radius) {
            if (kt>0. && old.clearance<0.) report.separation_release+=.5*sq(old.shear)/(kt*reference);
            return;
        }
        const double overlap=radius-gap;
        if (!(overlap<=limit))
            throw std::runtime_error("Contact penetration limit exceeded at node "+std::to_string(i));
        const double offset=side*radius;
        const double k=penalty*reference;
        const double vn=dot(relative,n);
        const double elastic=k*overlap;
        const double normal=std::max(0.,elastic-damping*std::sqrt(k*mass)*vn);
        const double fraction=sq(old.normal)==0. ? 0. :
            old.clearance>0. ? overlap/(old.clearance+overlap) : 1.;
        if (kt>0. && normal>0.) {
            // Minimal rotation, not a projection: a transported sticking
            // spring retains its length when a facet normal changes.
            Vec spring=old.shear;
            if (sq(spring)>0.) {
                const double den=1.+dot(old.normal,n);
                if (den<1.e-10)
                    throw std::runtime_error("Ambiguous Q4 friction transport after normal reversal.");
                spring-=(old.normal+n)*(dot(old.shear,n)/den);
            }
            // Only slide during the closed fraction of the increment.
            // Unbracketed entry from an open rim starts a fresh spring.
            const Vec v=relative+velocity.d*offset;
            const double stiffness=kt*reference;
            const Vec trial=spring+(v-n*dot(v,n))*(dt*fraction*stiffness);
            const double cap=mu*normal, magnitude=norm(trial);
            next.shear=magnitude>cap ? trial*(cap/magnitude) : trial;
            report.friction+=cap*std::max(0.,magnitude-cap)/stiffness;
            report.spring+=.5*sq(next.shear)/stiffness;
        } else if (kt>0.) {
            report.separation_release+=.5*sq(old.shear)/(kt*reference);
        }
        const Vec force=n*normal-next.shear;
        const Vec couple=-offset*next.shear;
        load.x+=force;
        load.d+=couple;
        report.force+=force;
        report.moment+=cross(p.x,force)+cross(p.d,couple);
        report.penetration=std::max(report.penetration,overlap);
        report.active+=1;
        report.spring+=.5*elastic*overlap;
        report.damping+=(elastic-normal)*vn*dt*fraction;
    }
};
} // namespace afm_q4
