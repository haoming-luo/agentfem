// SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "_q4_vec.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace afm_q4 {

// Scratch only: local geometric certificates, never an accepted gap or force.
// A Track belongs to one query and must not outlive its immutable surface.
class Surface;
struct Track {
    const Surface* owner = nullptr;
    Vec anchor{};
    double reach = 0, motion2 = -1;
    std::vector<int> faces;
};

class Surface {
    struct Projection {
        Vec delta;     // query minus nearest point
        int feature;   // 0 interior, i+1 opposite edge, -(i+1) vertex
    };
    struct Face {
        Vec a, ab, ac, normal, dv, dw;
        double inv2[3];
        int node[3], adjacent[3] = {-1, -1, -1};

        Projection project(Vec x, double tol) const {
            Vec d = x - a;
            double v = dot(d, dv), w = dot(d, dw), u = 1 - v - w;
            if (u > tol && v > tol && w > tol)
                return {normal * dot(d,normal), 0};
            // In a vertex Voronoi region both outgoing directions are obtuse.
            double b = dot(d, ab), c = dot(d, ac);
            if (b <= 0 && c <= 0) return {d, -1};
            Vec db = d - ab, dc = d - ac, bc = ac - ab;
            double e = dot(db, bc);
            if (e <= 0 && dot(db, ab) >= 0) return {db, -2};
            if (dot(dc, bc) >= 0 && dot(dc, ac) >= 0) return {dc, -3};
            auto segment=[&](Vec off, Vec side, double t, int j, int k) {
                int feature=t<=tol ? -1-j : 1-t<=tol ? -1-k : 4-j-k;
                return Projection{off-side*t,feature};
            };
            if (w <= 0 && b >= 0 && dot(db, ab) <= 0)
                return segment(d, ab, b*inv2[2], 0, 1);
            if (v <= 0 && c >= 0 && dot(dc, ac) <= 0)
                return segment(d, ac, c*inv2[1], 0, 2);
            if (u <= 0) return segment(db, bc, e*inv2[0], 1, 2);
            int edge = u <= tol ? 1 : v <= tol ? 2 : 3;
            if ((u<=tol) + (v<=tol) + (w<=tol) > 1)
                edge = u > tol ? -1 : v > tol ? -2 : -3;
            return {normal * dot(d,normal), edge};
        }
    };
    struct Vertex { std::vector<int> star; bool rim=false; };
    struct Box {
        Vec lo, hi;
        void add(Vec p) {
            lo = {std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
            hi = {std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
        }
        double distance2(Vec p) const {
            Vec q{std::clamp(p.x,lo.x,hi.x),std::clamp(p.y,lo.y,hi.y),
                  std::clamp(p.z,lo.z,hi.z)};
            return sq(p-q);
        }
    };
    struct Node { Box box; int first, end, skip; };

    std::vector<Face> faces;
    std::vector<Vertex> vertices;
    std::vector<Node> tree;
    std::vector<int> order;
    double tolerance, bary_tol, tie, padding, skin;

    // Preorder layout: a failed box distance test skips the entire subtree.
    void split(int first, int end) {
        Vec p = faces[order[first]].a;
        Box b{p,p};
        for (int i=first;i<end;++i) {
            const auto& f = faces[order[i]];
            b.add(f.a); b.add(f.a + f.ab); b.add(f.a + f.ac);
        }
        const int index = int(tree.size());
        tree.push_back({b,first,end,0});
        if (end-first > 4) {
            const Vec span = b.hi-b.lo;
            auto key = [&](int i) {
                const auto& f = faces[i];
                Vec c = f.a + (f.ab+f.ac)*(1./3);
                return span.z > std::max(span.x,span.y) ? c.z : span.x > span.y ? c.x : c.y;
            };
            int middle = first+(end-first)/2;
            std::nth_element(order.begin()+first,order.begin()+middle,order.begin()+end,
                             [&](int a,int b){return key(a)<key(b);});
            split(first,middle); split(middle,end);
        }
        tree[index].skip = int(tree.size());
    }

    void rebuild(Track& t, Vec x, double cutoff) const {
        t.owner = nullptr;
        t.faces.clear();
        double slack = padding + tie, r = cutoff + skin + slack;
        double empty = std::numeric_limits<double>::infinity();
        Vec witness{};
        double best = r*r;
        for (int i=0;i<int(tree.size());) {
            const auto& node = tree[i];
            double lower = node.box.distance2(x);
            if (lower > r*r) {
                empty = std::min(empty,lower);
                i=node.skip;
            } else {
                if (node.skip==i+1) {
                    for (int j=node.first;j<node.end;++j) {
                        int id = order[j];
                        Vec d = faces[id].project(x,bary_tol).delta;
                        double d2=sq(d);
                        if (d2 > r*r) {
                            empty = std::min(empty,d2);
                            continue;
                        }
                        if (d2 <= best) { best=d2; witness=d; }
                        t.faces.push_back(id);
                    }
                }
                ++i;
            }
        }
        // As in FeatureSearch._motion_limit, a convex projection P cannot
        // beat a fixed witness Q under motion <= skin if the squared gap
        // exceeds 2 skin |P-Q| + skin². Empty lists certify separation.
        double motion = skin;
        if (t.faces.empty()) {
            motion = std::max(skin, std::sqrt(empty) - cutoff - slack);
        } else {
            double bound = std::sqrt(best) + slack;
            auto safe = [&](int id) {
                Vec d = faces[id].project(x,bary_tol).delta;
                return sq(d) > bound*bound + skin*(2*norm(d-witness) + skin);
            };
            t.faces.erase(std::remove_if(t.faces.begin(),t.faces.end(),safe),t.faces.end());
            std::sort(t.faces.begin(),t.faces.end());
        }
        t.anchor=x;
        t.reach=cutoff;
        t.motion2=motion*motion;
        t.owner=this;
    }

    bool rim(int i, int feature) const {
        const auto& f=faces[i];
        if (feature<0) return vertices[f.node[-feature-1]].rim;
        return feature>0 && f.adjacent[feature-1]<0;
    }

    // Resolve rounded ties on a seam: the projection onto an incident edge
    // cannot beat an interior minimum of its triangle at a different point.
    bool subset(int a, int small, int b, int large) const {
        if (!small || large<0 || (small>0 && large>0)) return false;
        if (small>0) return faces[a].adjacent[small-1]==b;
        for (int j=0;j<3;++j)
            if (j+1!=large && faces[b].node[j]==faces[a].node[-1-small]) return true;
        return false;
    }

    // A common edge has one closest point but may have two different
    // incident normals. Recover the signed feature distance, not a
    // projection onto an arbitrary face plane.
    void oriented(int i, Projection p, double& gap, Vec& n) const {
        const Face& f=faces[i];
        n=f.normal;
        gap=dot(n,p.delta);
        if (!p.feature) return;
        bool corner=false;
        auto check=[&](int j) {
            Vec b=faces[j].normal;
            if (sq(b-n) <= 1.e-20) return;
            if (std::abs(gap)<=tolerance || dot(b,p.delta)*gap<=0)
                throw std::runtime_error("Ambiguous normal at triangle tool feature.");
            corner=true;
        };
        if (p.feature>0) check(f.adjacent[p.feature-1]);
        else for (int j:vertices[f.node[-p.feature-1]].star) check(j);
        if (corner) {
            gap=std::copysign(norm(p.delta),gap);
            n=p.delta*(1./gap);
        }
    }

public:
    // Pass consistently oriented facets in stable facet-ID order. An exact
    // coordinate match denotes a shared vertex of the reviewed tool.
    Surface(const double* xyz, int count, double radius, double tol=0., double ambiguity=0.) {
        if (!xyz || count<=0 || !(radius>0 && tol>=0 && ambiguity>=0)
            || !std::isfinite(radius+tol+ambiguity))
            throw std::invalid_argument("Invalid triangle tool dimensions.");
        Vec a{xyz[0],xyz[1],xyz[2]};
        Box b{a,a};
        for (int i=0;i<count;++i) {
            for (int j=0;j<3;++j) {
                const double* v=xyz+9LL*i+3*j;
                if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2]))
                    throw std::invalid_argument("Nonfinite tool vertex.");
                b.add({v[0],v[1],v[2]});
            }
        }
        double scale=norm(b.hi-b.lo);
        if (!(scale>0 && std::isfinite(scale)))
            throw std::invalid_argument("Triangle surface needs a finite nonzero extent.");
        tolerance = tol>0 ? tol : scale*1.e-12;
        bary_tol = tolerance/scale;
        tie = ambiguity>0 ? ambiguity : tolerance;
        padding = 64*std::numeric_limits<double>::epsilon()
                  * std::max({scale,norm(b.lo),norm(b.hi),radius});
        // A short window keeps candidates sparse for finely faceted tools.
        // Its size affects only rebuild cost, never the physical cutoff.
        skin = 0.04 * radius;
        std::map<std::array<double,3>,int> ids;
        std::map<std::pair<int,int>,std::pair<int,int>> edges;
        faces.resize(count);
        order.reserve(count);
        for (int i=0;i<count;++i) {
            Face& f=faces[i];
            Vec p[3];
            for (int k=0;k<3;++k) {
                p[k]={xyz[0],xyz[1],xyz[2]};
                auto id=ids.try_emplace({xyz[0],xyz[1],xyz[2]},int(ids.size()));
                if (id.second) vertices.emplace_back();
                f.node[k]=id.first->second;
                vertices[f.node[k]].star.push_back(i);
                xyz+=3;
            }
            f.a=p[0]; f.ab=p[1]-p[0]; f.ac=p[2]-p[0];
            Vec cross_ab_ac=cross(f.ab,f.ac);
            double area=norm(cross_ab_ac);
            if (!(area>tolerance*scale && std::isfinite(area)))
                throw std::invalid_argument("Degenerate triangle in rigid tool.");
            f.normal=cross_ab_ac*(1./area);
            f.dv=cross(f.ac,f.normal)*(1./area);
            f.dw=cross(f.normal,f.ab)*(1./area);
            for (int k=0;k<3;++k) {
                int j=(k+1)%3,l=(k+2)%3;
                f.inv2[k]=1./sq(p[l]-p[j]);
                auto edge=edges.emplace(std::minmax(f.node[j],f.node[l]),std::make_pair(i,k));
                if (!edge.second) {
                    auto [other,r]=edge.first->second;
                    auto& g=faces[other];
                    if (g.adjacent[r]>=0 || g.node[(r+1)%3]!=f.node[l])
                        throw std::invalid_argument("Inconsistent or nonmanifold triangle edge.");
                    g.adjacent[r]=i;
                    f.adjacent[k]=other;
                }
            }
            order.push_back(i);
        }
        for (const Face& f:faces)
            for (int k=0;k<3;++k)
                if (f.adjacent[k]<0)
                    vertices[f.node[(k+1)%3]].rim=vertices[f.node[(k+2)%3]].rim=true;
        split(0,count);
    }

    // Conservative exclusion for a motionless planar blank. Separation
    // in Z suffices even if the blank extends past the edges of the tool.
    bool clear_of_plane(double local_z, double reach) const {
        const auto& b=tree.front().box;
        return local_z<b.lo.z-reach-padding || local_z>b.hi.z+reach+padding;
    }

    // Closed search ball in tool coordinates. Gap positive on the admissible
    // side. Open rims leave contact; different equally near interior points
    // have no unique normal. A broad-phase miss says nothing beyond cutoff.
    bool closest(Track& t, Vec x, double cutoff, double& gap, Vec& n) const {
        if (!(cutoff>=0 && std::isfinite(cutoff*cutoff) && std::isfinite(sq(x))))
            throw std::invalid_argument("Nonfinite point or invalid triangle cutoff.");
        if (t.owner!=this || cutoff>t.reach || sq(x-t.anchor)>t.motion2)
            rebuild(t,x,cutoff+0.25*skin);
        int winner=-1;
        Projection p{};
        double best=cutoff*cutoff;
        bool tied=false;
        for (int i:t.faces) {
            Projection q=faces[i].project(x,bary_tol);
            double d2=sq(q.delta);
            if (d2>best+tie*tie) continue;
            if (winner<0 || d2+tie*tie<best) {
                if (d2>best) continue;
                winner=i; p=q; best=d2; tied=false;
            } else if (sq(q.delta-p.delta)>tie*tie) {
                if (subset(i,q.feature,winner,p.feature)) continue;
                if (subset(winner,p.feature,i,q.feature)) {
                    winner=i; p=q; best=d2; continue;
                }
                if (rim(i,q.feature) && rim(winner,p.feature)) continue;
                tied=true;
            }
        }
        if (tied) {
            // Squaring a large normal distance can erase the small in-plane
            // distinction between an interior foot and either incident edge.
            // Resolve the entire tie before declaring a nonunique projection.
            std::vector<std::pair<int,Projection>> near;
            for (int i:t.faces) {
                auto q=faces[i].project(x,bary_tol);
                if (sq(q.delta)<=best+tie*tie) near.emplace_back(i,q);
            }
            winner=-1;
            for (const auto& [i,q]:near) {
                bool shadowed=false;
                if (q.feature) for (const auto& [j,r]:near)
                    if (i!=j && subset(i,q.feature,j,r.feature)) {
                        shadowed=true; break;
                    }
                if (shadowed) continue;
                if (winner<0) { winner=i; p=q; }
                else if (sq(q.delta-p.delta)>tie*tie &&
                         !(rim(i,q.feature) && rim(winner,p.feature)))
                    throw std::runtime_error("Distinct closest points on triangle tool.");
            }
            if (winner<0) throw std::runtime_error("Unresolved projection on triangle tool.");
        }
        if (winner<0 || rim(winner,p.feature)) return false;
        oriented(winner,p,gap,n);
        return true;
    }
};
} // namespace afm_q4
