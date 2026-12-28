// SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "_q4_j2.h"
#include "_q4_vec.h"
#include <stdexcept>
#include <string>

namespace afm_q4 {
// Bilinear interpolation on the reference xy chart. Derivatives and the
// affine-orthogonal hourglass vector are evaluated once by the mesh adapter.
struct Quad {
    int id[4];
    double dx[4], dy[4], hg[4], area, stiffness, twist, nodal_area[4];
    double xx=0, xy=0, yy=0, rx=0, ry=0, rz=0, bound=0;
};
struct Rule { double z, weight; };
struct Chart {
    double l=1, s=0, r=1, xx=0, yy=0, xy=0;
};
struct Dof { Vec x, d; };
struct Point {
    Vec x, d;
    Dof internal;
    double area;
};
struct Local {
    Dof f[4];
    double area_stretch, plastic, hourglass;
};
struct Section {
    J2 law;
    double gauge, transverse;
    int count;
    const Rule* rule;
};
struct Work {
    double kinetic=0, plastic=0, hourglass=0, internal=0, external=0;
    double projection_loss=0, kinetic_correction=0, idle=0;
};

// Transport the two material modes by the surface polar rotation.
// The QR basis alone would make the stiffness depend on the orientation
// of the reference axes under finite stretch. Include the virtual work
// of both the basis and its additional in-plane polar angle.
struct Stabilizer {
    Vec force{}, gx{}, gy{};
    double energy=0;
};
inline Stabilizer enhance(const Quad& q, Vec h, Vec e1, Vec e2, Vec e3,
                          double L, double S, double R, double hn) {
    if (!q.bound) return {};
    const double x=dot(e1,h), y=dot(e2,h), w=L+R, inv=1./std::sqrt(w*w+S*S);
    const double c=w*inv, s=-S*inv;
    const double u=c*x+s*y, v=c*y-s*x;
    const double a=q.xx*u+q.xy*v, b=q.xy*u+q.yy*v;
    const double g=u*a+v*b;
    // Continue the energy linearly in its modal norm above the plane-
    // stress compliance bound. This is a recoverable numerical force,
    // not a plastic strain or a second material update.
    const double scale=g>q.bound ? std::sqrt(q.bound/g) : 1.;
    const double du=q.rx*u+q.ry*v, dv=q.ry*u+q.rz*v;
    const double ax=a*scale+du, ay=b*scale+dv;
    const double fx=c*ax-s*ay, fy=s*ax+c*ay;
    const double torque=y*fx-x*fy, k=torque*R*inv*inv;
    return {e1*fx+e2*fy,
            e2*torque+e3*(hn*fx)-(e1*S+e2*w)*k,
            e3*(hn*fy)+(e2*S-e1*w)*k,
            (g>q.bound ? g*scale-.5*q.bound : .5*g)+.5*(u*du+v*dv)};
}

inline void integrate(const Quad& c, const Section& material, const Point* points,
                      const Chart& previous, Chart& chart, const Layer* before,
                      Layer* after, Local& work, size_t index) {
    work={};
    Vec a{}, b{}, da{}, db{}, director{}, centre{}, h{}, hd{};
    for (int j=0;j<4;++j) {
        const auto& p=points[c.id[j]];
        a+=p.x*c.dx[j]; b+=p.x*c.dy[j];
        da+=p.d*c.dx[j]; db+=p.d*c.dy[j];
        director+=p.d*.25;
        centre+=p.x*.25;
        h+=p.x*c.hg[j]; hd+=p.d*c.hg[j];
    }
    // QR frame follows rigid motion. Use the symmetric incremental
    // velocity gradient and changes of director curvature in that frame.
    const Vec normal=cross(a,b);
    const double jac=norm(normal);
    if (!(jac>0 && std::isfinite(jac) && dot(normal,director)>0))
        throw std::runtime_error("Degenerate or reversed Q4 director at cell "+std::to_string(index));
    // A bilinear patch can fold at one vertex while the centre still
    // has positive area. Check the oriented surface map at all corners.
    for (int j=0;j<4;++j) {
        const auto& p=points[c.id[j]];
        const Vec next=points[c.id[(j+1)%4]].x-p.x;
        const Vec prev=points[c.id[(j+3)%4]].x-p.x;
        if (!(dot(cross(next,prev),p.d)>0))
            throw std::runtime_error("Folded Q4 corner at cell "+std::to_string(index));
    }
    const Vec e1=unit(a), e3=normal*(1/jac), e2=cross(e3,e1);
    const double L=norm(a), S=dot(b,e1), R=dot(b,e2);
    const Vec gx=da*(1/L), gy=(db-gx*S)*(1/R);
    chart={L,S,R,dot(gx,e1),dot(gy,e2),dot(gx,e2)+dot(gy,e1)};
    const double ex=2*(L-previous.l)/(L+previous.l);
    const double ey=2*(R-previous.r)/(R+previous.r);
    const double gamma=(2*(S-previous.s)-ex*(S+previous.s))/(R+previous.r);
    const double volume=c.area*material.gauge, thickness=material.gauge/jac;
    Vec n{},m{};
    for (int i=0;i<material.count;++i) {
        const double z=material.rule[i].z*thickness, w=material.rule[i].weight*volume;
        double dissipation;
        Layer& law=after[i];
        if (!update(material.law,before[i],law,ex+z*(chart.xx-previous.xx),
                    ey+z*(chart.yy-previous.yy),gamma+z*(chart.xy-previous.xy),dissipation))
            throw std::runtime_error("Plane stress return failed at cell "+std::to_string(index)+
                                     ", layer "+std::to_string(i+1));
        const Vec stress{law.mean+law.dev,law.mean-law.dev,law.shear};
        n+=stress*w;
        m+=stress*(w*z);
        work.plastic+=w*dissipation;
    }

    // A fifth zero-energy mode remains after stabilizing the four
    // bilinear field patterns: an antisymmetric director gradient. Its
    // shear vanishes at the centre, but not over the rest of the cell.
    const double skew=dot(gx,e2)-dot(gy,e1);
    const double correction=c.twist*skew;
    work.hourglass+=.5*correction*skew;
    const Vec rx=e1*m.x+e2*(m.z+correction), ry=e1*(m.z-correction)+e2*m.y;
    const Vec spin=cross(gx,rx)+cross(gy,ry);
    // Tie transverse shear to paired edge midpoints. The edge chord
    // cancels the average Kirchhoff slope even on a skew trapezoid.
    Vec g[4];
    for (int j=0;j<4;++j) {
        const double dx=c.dx[j]/L, dy=(c.dy[j]-S*dx)/R;
        g[j]=e1*dx+e2*dy;
    }
    const Vec xi=g[1]+g[2], eta=g[2]+g[3];
    auto chord=[&](int i, int j) {
        const auto &p=points[c.id[i]], &q=points[c.id[j]];
        return dot(p.d+q.d,q.x-p.x);
    };
    const Vec strain=(xi*(chord(0,1)+chord(3,2))+eta*(chord(0,3)+chord(1,2)))*.25;
    const Vec shear=strain*(volume*material.transverse);
    auto edge=[&](int i, int j, double w) {
        auto &p=points[c.id[i]], &q=points[c.id[j]];
        const Vec f=(p.d+q.d)*w, couple=(q.x-p.x)*w;
        work.f[i].x-=f; work.f[j].x+=f;
        work.f[i].d+=couple; work.f[j].d+=couple;
    };
    const double u=.25*dot(shear,xi), v=.25*dot(shear,eta);
    edge(0,1,u); edge(3,2,u); edge(0,3,v); edge(1,2,v);
    // Variations of L, R and S also change the current curvature basis.
    const double shear_xy=n.z-dot(gx,ry);
    const Vec fx=e1*(n.x-dot(gx,rx))+e2*(shear_xy-dot(spin,e3))+e3*dot(spin,e2);
    const Vec fy=e1*shear_xy+e2*(n.y-dot(gy,ry))+e3*(-dot(spin,e1));
    const double kd=c.stiffness*material.gauge*material.gauge/12;
    // Remove the Kirchhoff twist from transverse hourglass motion. For
    // w = k*x*y the bilinear displacement is real bending: d = ez-grad(w).
    // Delta is the remaining transverse mismatch, not the entire checkerboard.
    double coupling=0.;
    for (int j=0;j<4;++j) {
        const auto& p=points[c.id[j]];
        coupling+=.5*c.hg[j]*dot(p.d-director,p.x-centre);
    }
    const double hn=dot(e3,h), delta=hn+coupling;
    const auto extra=enhance(c,h,e1,e2,e3,L,S,R,hn);
    work.hourglass+=extra.energy;
    work.hourglass+=.5*(c.stiffness*(sq(h-e3*hn)+delta*delta)+kd*sq(hd));
    for (int j=0;j<4;++j) {
        auto& p=points[c.id[j]];
        const double dx=c.dx[j]/L, dy=(c.dy[j]-S*dx)/R;
        const auto du=(h+e3*coupling)*c.hg[j]-e3*(coupling*dot(h,g[j]))
            +((p.d-director)*c.hg[j]-hd*.25)*(.5*delta);
        const auto dd=((p.x-centre)*c.hg[j]-h*.25)*(.5*delta);
        work.f[j].x+=fx*dx+fy*dy+du*c.stiffness-strain*dot(shear,g[j]);
        if (c.bound)
            work.f[j].x+=extra.force*c.hg[j]+extra.gx*dx+extra.gy*dy;
        work.f[j].d+=rx*dx+ry*dy+hd*(kd*c.hg[j])+dd*c.stiffness;
    }
    work.area_stretch=jac;
}
} // namespace afm_q4
