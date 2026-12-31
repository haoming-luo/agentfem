// SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>

namespace afm_q4 {
struct Vec {
    double x, y, z;
    Vec operator+(Vec v) const { return {x+v.x, y+v.y, z+v.z}; }
    Vec operator-(Vec v) const { return {x-v.x, y-v.y, z-v.z}; }
    Vec operator-() const { return {-x,-y,-z}; }
    Vec operator*(double a) const { return {x*a,y*a,z*a}; }
    Vec& operator+=(Vec v) { return *this = *this+v; }
    Vec& operator-=(Vec v) { return *this = *this-v; }
};
inline Vec operator*(double s, Vec v) { return v*s; }
inline double dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
inline Vec cross(Vec a, Vec b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
inline double sq(Vec a) { return dot(a,a); }
inline double norm(Vec a) { return std::sqrt(sq(a)); }
inline Vec unit(Vec a) { return a*(1./norm(a)); }
inline constexpr Vec ez{0.,0.,1.};
} // namespace afm_q4
