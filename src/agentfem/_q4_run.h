// SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "_q4_contact.h"
#include "_q4_lanes.h"
#include <utility>

namespace afm_q4 {
struct Node {
    Vec initial;
    double area, mass, inertia;
    int mask;
    double contact_gauge;
};
struct Motion { Dof u,v,a; };
struct Frame {
    std::vector<Motion> nodes;
    std::vector<Dof> internal, external;
    std::vector<Chart> chart;
    std::vector<Layer> layers;
    std::vector<Slip> shear;
    std::vector<ContactReport> contacts;
    Work work{};
    Frame(size_t n,size_t m,int l,size_t tools)
        : nodes(n), internal(n), external(n), chart(m), layers(m*l), shear(n*tools), contacts(tools) {}
};
inline void restrict_motion(Vec& a, int bits) {
    if (bits&1) a.x=0;
    if (bits&2) a.y=0;
    if (bits&4) a.z=0;
}

// Only the complete accepted generation is observable. The mutable
// candidate lists do not participate in constitutive or contact history.
struct Plan {
    std::vector<Node> nodes;
    std::vector<Quad> cells;
    std::vector<double> hardening;
    std::vector<Rule> rule;
    Section section{};
    std::vector<Tool> tools;
    std::vector<Point> points;
    std::vector<Local> local;
    Frame accepted, trial;
    Lanes lanes;
    double dt;
    size_t increment=0;
    bool busy=false;

    // Fixed blocks keep the order of the energy and reaction reductions
    // independent of worker count. All history remains nodal.
    static constexpr size_t block=64;
    struct Partial {
        double internal=0,external=0,kinetic=0,loss=0,correction=0;
    };
    std::vector<Partial> totals;
    std::vector<ContactReport> reactions;
    std::vector<Vec> speed;

    Plan(size_t n,size_t m,int l,size_t faces,double step)
        : nodes(n),cells(m),rule(l),points(n),local(m),accepted(n,m,l,faces),
          trial(n,m,l,faces),dt(step),totals((n+block-1)/block),
          reactions(totals.size()*faces),speed(faces) { tools.reserve(faces); }

    void residual(const Dof* probe=nullptr) {
        trial.work={};
        trial.work.plastic=accepted.work.plastic;
        const double half=.5*dt;
        for (size_t i=0;i<nodes.size();++i) {
            const auto& before=accepted.nodes[i];
            auto& current=trial.nodes[i];
            current.v={before.v.x+before.a.x*half,before.v.d+before.a.d*half};
            current.u=probe ? probe[i] : Dof{before.u.x+current.v.x*dt,before.u.d+current.v.d*dt};
            Vec d=ez+current.u.d;
            if (!(sq(d)>.25 && std::isfinite(sq(d))))
                throw std::runtime_error("Degenerate Q4 director at node "+std::to_string(i));
            d=unit(d);
            current.u.d=d-ez;
            current.v.d-=d*dot(d,current.v.d);
            points[i]={nodes[i].initial+current.u.x,d,{},0.};
        }
        lanes.run(cells.size(),[&](size_t begin,size_t end) {
            for (size_t i=begin;i<end;++i) {
                const auto k=i*section.count;
                integrate(cells[i],section,points.data(),accepted.chart[i],trial.chart[i],
                          accepted.layers.data()+k,trial.layers.data()+k,local[i],i);
            }
        });
        for (size_t i=0;i<cells.size();++i) {
            const auto& c=local[i];
            trial.work.plastic+=c.plastic;
            trial.work.hourglass+=c.hourglass;
            for (int j=0;j<4;++j) {
                Point& p=points[cells[i].id[j]];
                p.internal.x+=c.f[j].x;
                p.internal.d+=c.f[j].d;
                // Use identical weights on both sides of the isochoric
                // thickness ratio, including at shared and rim nodes.
                p.area+=cells[i].nodal_area[j]*c.area_stretch;
            }
        }
    }

    // A force-free reference state remains exactly at rest. Check every
    // prescribed position and motion limit. Static faces retain their
    // gap history; a moving face must stay outside even the search band.
    // The first uncertified interval irrevocably enables full integration.
    bool at_rest(const double* path) const {
        const auto& w=accepted.work;
        if (w.idle!=double(increment) || w.kinetic!=0.) return false;
        const double z=nodes.front().initial.z;
        for (size_t j=0;j<tools.size();++j) {
            const auto& t=tools[j];
            const Vec now{path[3*j],path[3*j+1],path[3*j+2]};
            const Vec was=accepted.contacts[j].position;
            if (now.x==was.x && now.y==was.y && now.z==was.z) continue;
            const double reach=.5*section.gauge+t.limit;
            if (!(sq(now-was)<t.limit*t.limit) ||
                !t.surface.clear_of_plane(z-was.z,reach) ||
                !t.surface.clear_of_plane(z-now.z,reach)) return false;
        }
        return true;
    }

    void finish_block(size_t b) {
        for (size_t j=0;j<tools.size();++j) {
            auto& r=reactions[b*tools.size()+j];
            r={};
            r.position=trial.contacts[j].position;
        }
        double internal=0,external=0,kinetic=0,loss=0,correction=0;
        for (size_t i=b*block;i<std::min(nodes.size(),(b+1)*block);++i) {
            const auto& node=nodes[i];
            const auto& p=points[i];
            auto& next=trial.nodes[i];
            Dof load{};
            for (size_t j=0;j<tools.size();++j) {
                const auto id=j*nodes.size()+i;
                auto& r=reactions[b*tools.size()+j];
                tools[j].add(i,p,node.area,node.mass,node.contact_gauge,next.v,load,speed[j],dt,accepted.shear[id],
                             trial.shear[id],r);
            }
            // Directors have two tangent degrees of freedom. There is no
            // artificial drilling inertia or work along the unit normal.
            Vec x=load.x-p.internal.x,d=load.d-p.internal.d;
            d-=p.d*dot(p.d,d);
            restrict_motion(x,node.mask);
            restrict_motion(d,node.mask>>3);
            next.a={x*(1/node.mass),d*(1/node.inertia)};
            // The old and new director forces act on opposite sides of
            // the tangent projection. Its small kinetic loss is not plastic
            // work. K - dt² a^T M a / 8 is the central-difference invariant.
            trial.internal[i]=p.internal;
            trial.external[i]=load;
            const auto& previous=accepted.nodes[i];
            const Vec raw=previous.v.d+previous.a.d*(.5*dt);
            auto power=[&](const Dof& f, const Dof& g) {
                return dot(next.v.x,f.x+g.x)+dot(raw,f.d)+dot(next.v.d,g.d);
            };
            internal+=power(accepted.internal[i],p.internal);
            external+=power(accepted.external[i],load);
            loss+=node.inertia*sq(raw-next.v.d);
            correction+=node.mass*sq(next.a.x)+node.inertia*sq(next.a.d);
            next.v.x+=next.a.x*(.5*dt);
            next.v.d+=next.a.d*(.5*dt);
            kinetic+=node.mass*sq(next.v.x)+node.inertia*sq(next.v.d);
        }
        totals[b]={internal,external,kinetic,loss,correction};
    }

    void advance(const double* positions) {
        if (at_rest(positions)) {
            for (size_t j=0;j<tools.size();++j)
                accepted.contacts[j].position={positions[3*j],positions[3*j+1],positions[3*j+2]};
            accepted.work.idle=double(++increment);
            return;
        }
        residual();
        // Force and velocity at the same material point. Internal and
        // external work are separate from dissipation and hourglass energy.
        for (size_t j=0;j<tools.size();++j) {
            auto& face=trial.contacts[j];
            const auto& old=accepted.contacts[j];
            face={};
            face.position={positions[3*j],positions[3*j+1],positions[3*j+2]};
            face.friction=old.friction;
            face.damping=old.damping;
            face.separation_release=old.separation_release;
        }
        for (size_t j=0;j<tools.size();++j)
            speed[j]=(trial.contacts[j].position-accepted.contacts[j].position)*(1/dt);
        lanes.run(totals.size(),[&](size_t first,size_t last) {
            for (size_t b=first;b<last;++b) finish_block(b);
        });
        double internal=0,external=0,kinetic=0,loss=0,correction=0;
        for (size_t b=0;b<totals.size();++b) {
            const auto& sum=totals[b];
            internal+=sum.internal; external+=sum.external;
            kinetic+=sum.kinetic; loss+=sum.loss; correction+=sum.correction;
            for (size_t j=0;j<tools.size();++j) {
                auto& dst=trial.contacts[j];
                const auto& r=reactions[b*tools.size()+j];
                dst.force+=r.force;
                dst.moment+=r.moment;
                dst.active+=r.active;
                dst.penetration=std::max(dst.penetration,r.penetration);
                dst.friction+=r.friction;
                dst.damping+=r.damping;
                dst.separation_release+=r.separation_release;
                dst.spring+=r.spring;
            }
        }
        auto& w=trial.work;
        w.idle=accepted.work.idle;
        w.kinetic=.5*kinetic;
        w.internal=accepted.work.internal+.5*dt*internal;
        w.external=accepted.work.external+.5*dt*external;
        w.projection_loss=accepted.work.projection_loss+.5*loss;
        w.kinetic_correction=.125*dt*dt*correction;
        if (!std::isfinite(kinetic+w.plastic+w.hourglass+w.internal+w.external+loss+correction))
            throw std::runtime_error("Nonfinite Q4 increment.");
        for (size_t j=0;j<tools.size();++j) {
            auto& r=trial.contacts[j];
            const auto& last=accepted.contacts[j];
            r.tool_work=last.tool_work+.5*dot(r.force+last.force,r.position-last.position);
            if (!std::isfinite(r.friction+r.tool_work+r.damping+r.spring+r.separation_release+sq(r.moment)))
                throw std::runtime_error("Nonfinite Q4 contact history.");
        }
        std::swap(accepted,trial);
        ++increment;
    }
};
} // namespace afm_q4
