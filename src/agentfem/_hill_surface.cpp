// SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
// SPDX-License-Identifier: Apache-2.0
// Hill48 and Barlat-Lian plane stress for material axes aligned with the reference surface.
// Solve the same exponential return, eliminating thickness analytically.
// Hill uses D and dp; Barlat uses M/E and dp. Differentiate through the
// converged equations w.r.t. the three entries of the surface metric.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "_q4_bind.h"

namespace {
// The local return needs four independent variables. Only a requested
// tangent needs the other three (surface metric) seeds.
template<int N> struct Jet {
    double v, d[N];
    Jet(double value = 0, int i = -1) : v(value), d{} {
        if (i >= 0 && i < N)
            d[i] = 1;
    }
    friend Jet operator+(const Jet &a, const Jet &b) {
        Jet c(a.v + b.v);
        for (int i = 0; i < N; ++i)
            c.d[i] = a.d[i] + b.d[i];
        return c;
    }
    friend Jet operator-(const Jet &a, const Jet &b) {
        Jet c(a.v - b.v);
        for (int i = 0; i < N; ++i)
            c.d[i] = a.d[i] - b.d[i];
        return c;
    }
    friend Jet operator*(const Jet &a, const Jet &b) {
        Jet c(a.v * b.v);
        for (int i = 0; i < N; ++i)
            c.d[i] = a.d[i] * b.v + a.v * b.d[i];
        return c;
    }
    friend Jet operator/(const Jet &a, const Jet &b) {
        Jet c(a.v / b.v);
        for (int i = 0; i < N; ++i)
            c.d[i] = (a.d[i] - c.v * b.d[i]) / b.v;
        return c;
    }
    friend Jet chain(const Jet &a, double value, double slope) {
        Jet c(value);
        for (int i = 0; i < N; ++i)
            c.d[i] = slope * a.d[i];
        return c;
    }
};
template<class Dual>
Dual expd(const Dual &a) {
    double e = std::exp(a.v);
    return chain(a, e, e);
}
template<class Dual>
Dual logd(const Dual &a) { return chain(a, std::log(a.v), 1 / a.v); }
template<class Dual>
Dual root(const Dual &a) {
    double r = std::sqrt(a.v);
    return chain(a, r, .5 / r);
}

template<class Dual> struct Matrix {
    Dual a, b, c, d;
    Matrix transpose() const { return {a, c, b, d}; }
    Dual det() const { return a * d - b * c; }
    Matrix inverse() const {
        Dual h = 1 / det();
        return {d * h, 0 - b * h, 0 - c * h, a * h};
    }
    Matrix operator*(const Matrix &m) const {
        return {a * m.a + b * m.c, a * m.b + b * m.d, c * m.a + d * m.c, c * m.b + d * m.d};
    }
};

template<class T>
Matrix<T> pull_back(const Matrix<T> &inv, const Matrix<T> &C, const Matrix<T> &M) {
    return inv * C.inverse() * M * inv.transpose();
}

template<class Dual>
Matrix<double> values(const Matrix<Dual> &m) {
    return {m.a.v, m.b.v, m.c.v, m.d.v};
}

// Four equations, up to three right hand sides, partial pivoting.
template<int nrhs, class Dual>
bool solve(const Dual r[4], double b[4][3]) {
    double a[4][4];
    for (int i = 0; i < 4; ++i)
        std::copy_n(r[i].d, 4, a[i]);
    for (int k = 0; k < 4; ++k) {
        int p = k;
        for (int i = k + 1; i < 4; ++i)
            if (std::abs(a[i][k]) > std::abs(a[p][k]))
                p = i;
        if (!(std::abs(a[p][k]) > 1e-14))
            return false;
        if (p != k) {
            std::swap(a[p], a[k]);
            for (int j = 0; j < nrhs; ++j)
                std::swap(b[p][j], b[k][j]);
        }
        for (int i = k + 1; i < 4; ++i) {
            double f = a[i][k] / a[k][k];
            for (int j = k + 1; j < 4; ++j)
                a[i][j] -= f * a[k][j];
            for (int j = 0; j < nrhs; ++j)
                b[i][j] -= f * b[k][j];
        }
    }
    for (int i = 3; i >= 0; --i)
        for (int j = 0; j < nrhs; ++j) {
            for (int k = i + 1; k < 4; ++k)
                b[i][j] -= a[i][k] * b[k][j];
            b[i][j] /= a[i][i];
        }
    return true;
}

struct Law {
    double E, nu, A, B, H, S;
    const double *ep, *sy;
    Py_ssize_t n;
    template<class Dual> Dual strength(Dual p) const {
        auto k = std::upper_bound(ep, ep + n, p.v) - ep;
        if (k == 0 || k == n)
            return sy[k == 0 ? 0 : n - 1];
        double slope = (sy[k] - sy[k - 1]) / (ep[k] - ep[k - 1]);
        return chain(p, sy[k - 1] + (p.v - ep[k - 1]) * slope, slope);
    }
};

// Barlat-Lian 1989, even m=6,8. K = mean^2, J = radius^2.
// Expand in J to avoid differentiating eigenvectors at a repeated root.
// Work with stress / E. The off-diagonal tensor normal is half dq/dtau.
template<class Dual> struct Flow { Dual q, xx, yy, xy; };
template<class Dual>
Flow<Dual> barlat(Dual x, Dual y, Dual t, const Law &l) {
    const double a=l.A, h=l.B, pp=l.H*l.H;
    const Dual k=.5*(x+h*y), d=.5*(x-h*y), K=k*k, J=d*d+pp*t*t;
    Dual Y, u, v;
    if (l.S==6) {
        const double b=a+32*(2-a);
        Y=a*K*(K*K+15*J*(K+J))+b*J*J*J;
        u=a*k*(K*K+10*K*J+5*J*J);
        v=a*(5*K*K+10*K*J)+b*J*J;
    } else {
        const double b=a+128*(2-a);
        Y=a*K*(K*K*K+J*(28*K*K+J*(70*K+28*J)))+b*J*J*J*J;
        u=a*k*(K*K*K+J*(21*K*K+J*(35*K+7*J)));
        v=a*K*(7*K*K+J*(35*K+21*J))+b*J*J*J;
    }
    if (!(Y.v>0)) return {};
    double q=std::pow(Y.v,1/l.S);
    Dual eq=chain(Y,q,q/(l.S*Y.v)), factor=.5*eq/Y;
    return {eq, factor*(u+d*v), h*factor*(u-d*v), factor*pp*t*v};
}

// Row: six stresses, optional 6 x 6 tangent, ten state entries, thickness.
constexpr int state_offset(bool tangent) { return tangent ? 42 : 6; }

template<bool Barlat, bool Tangent = true>
bool point(const double *t, const double *old, const Law &l, double *out) {
    using Dual = Jet<Tangent ? 7 : 4>;
    using Mat = Matrix<Dual>;
    constexpr int offset = state_offset(Tangent);
    Mat base{old[0], old[1], old[3], old[4]};
    if (!(old[9] >= 0 && old[8] > 0 && std::abs(base.det().v * old[8] - 1) < 1e-8))
        return false;
    for (int i : {2, 5, 6, 7})
        if (old[i] != 0)
            return false;
    double g[3] = {};
    for (int i = 0; i < 9; i += 3) {
        g[0] += t[i] * t[i];
        g[1] += t[i + 1] * t[i + 1];
        g[2] += t[i] * t[i + 1];
    }
    Mat G{{g[0], 4}, {g[2], 6}, {g[2], 6}, {g[1], 5}};
    if (!(G.det().v > 1e-10))
        return false;
    Dual x[4] = {{0, 0}, {0, 1}, {0, 2}, {0, 3}};
    Dual strain[3];
    double previous[4]={}, change[4]={}, merit=0, alpha=1;
    for (int iter = 0; iter < (Barlat ? 100 : 20); ++iter) {
        Flow<Dual> flow{};
        if (Barlat && iter>0) {
            flow=barlat(x[0],x[1],x[2],l);
            if (!(flow.q.v>0)) return false;
            strain[0]=x[3]*flow.xx;
            strain[1]=x[3]*flow.yy;
            strain[2]=x[3]*flow.xy;
        } else {
            std::copy_n(x,3,strain);
        }
        // exp(D) = exp(mean) [cosh(r) I + sinhc(r) dev D].
        Dual mean = .5 * (strain[0] + strain[1]), h = .5 * (strain[0] - strain[1]), u = h * h + strain[2] * strain[2];
        Dual ch, sc;
        if (u.v < 1e-6) {
            ch = 1 + u * (.5 + u * (1. / 24 + u / 720));
            sc = 1 + u * (1. / 6 + u * (1. / 120 + u / 5040));
        } else {
            double r = std::sqrt(u.v), c = std::cosh(r), s = std::sinh(r) / r;
            ch = chain(u, c, .5 * s);
            sc = chain(u, s, .5 * (c - s) / u.v);
        }
        Dual e = expd(mean);
        Mat fp = Mat{e * (ch + h * sc), e * sc * strain[2], e * sc * strain[2], e * (ch - h * sc)} * base;
        Mat inv = fp.inverse(), C = inv.transpose() * G * inv;
        // 2D Hencky stress. atanh(sqrt(v))/sqrt(v) is regular at
        // repeated stretches. M33=0 determines log(elastic thickness).
        Dual m = .5 * (C.a + C.d), d = .5 * (C.a - C.d), s = .5 * (C.b + C.c);
        Dual area;
        if (!Barlat && iter >= 8) {
            // Small elastic stretches: Newton can cycle at roundoff when two
            // O(1) entries of C are subtracted. Evaluate C-I directly, using
            // Fp = exp(D) base and exp(2D)-I. Same residual, AD and tolerance.
            const Dual a = chain(2 * mean, std::expm1(2 * mean.v), std::exp(2 * mean.v));
            const Dual b = a + 2 * (1 + a) * u * sc * sc;
            const Dual w = 2 * (1 + a) * ch * sc;
            const Mat shift{b + w*h, w*strain[2], w*strain[2], b - w*h};
            const Mat old = base.transpose() * base;
            const Mat delta = base.transpose() * shift * base;
            const Mat diff{G.a - old.a - delta.a, G.b - old.b - delta.b,
                           G.c - old.c - delta.c, G.d - old.d - delta.d};
            const Mat L = inv.transpose() * diff * inv;
            m = 1 + .5 * (L.a + L.d);
            d = .5 * (L.a - L.d);
            s = .5 * (L.b + L.c);
            const Dual det_shift = L.a + L.d + L.det();
            area = .5 * chain(det_shift, std::log1p(det_shift.v), 1 / (1 + det_shift.v));
            C = {1 + L.a, L.b, L.c, 1 + L.d};
        } else {
            area = .5 * logd(C.det());
        }
        Dual v = (d * d + s * s) / (m * m);
        if (!(v.v < .999999 && m.v > 0))
            return false;
        Dual k;
        if (v.v < 1e-6)
            k = 1 + v * (1. / 3 + v * (1. / 5 + v / 7));
        else {
            double r = std::sqrt(v.v), a = std::atanh(r) / r;
            k = chain(v, a, .5 * (1 / (1 - v.v) - a) / v.v);
        }
        Dual pressure = (.5 * l.E / (1 - l.nu)) * area;
        Dual shear = (.5 * l.E / (1 + l.nu)) * k / m;
        Mat M{pressure + shear * d, shear * s, shear * s, pressure - shear * d};
        Dual sy = l.strength(old[9] + x[3]);
        if (!(sy.v > 0)) return false;
        double yield_limit = sy.v + std::max(sy.v * 1e-12, 16 * DBL_EPSILON * l.E);
        bool elastic = false;
        Dual r[4];
        if (Barlat) {
            if (iter==0) {
                Flow<Dual> trial=barlat(M.a/l.E,M.d/l.E,M.b/l.E,l);
                if (!std::isfinite(trial.q.v)) return false;
                elastic=trial.q.v*l.E<=yield_limit;
                if (!elastic) {
                    // Start on the old yield locus. Only the values change:
                    // the 4 independent variables keep their unit AD seeds.
                    double scale=(sy.v/l.E)/trial.q.v;
                    x[0].v=scale*M.a.v/l.E;
                    x[1].v=scale*M.d.v/l.E;
                    x[2].v=scale*M.b.v/l.E;
                    continue;
                }
            } else {
                r[0]=x[0]-M.a/l.E;
                r[1]=x[1]-M.d/l.E;
                r[2]=x[2]-M.b/l.E;
                r[3]=flow.q-sy/l.E;
            }
        } else {
            Dual n1 = l.A * M.a + l.H * M.d, n2 = l.H * M.a + l.B * M.d;
            Dual q2 = M.a * n1 + M.d * n2 + l.S * M.b * M.b;
            if (!std::isfinite(q2.v)) return false;
            elastic = iter == 0 && q2.v <= yield_limit * yield_limit;
            if (!elastic) {
                if (!(q2.v > 0)) return false;
                Dual q=root(q2);
                r[0]=x[0]-x[3]*n1/q;
                r[1]=x[1]-x[3]*n2/q;
                r[2]=x[2]-x[3]*(.5*l.S)*M.b/q;
                r[3]=(q-sy)/l.E;
            }
        }
        double dx[4][3] = {};
        if (!elastic) {
            double err = 0;
            for (int i = 0; i < 4; ++i) {
                if (!std::isfinite(r[i].v))
                    return false;
                err = std::max(err, std::abs(r[i].v));
                dx[i][0] = -r[i].v;
            }
            // At a barely active trial the projected seed can be within
            // tolerance with dp=0. Always take the first plastic correction.
            if (iter == (Barlat ? 1 : 0) || err > 8 * DBL_EPSILON) {
                if (Barlat) {
                    double norm=0;
                    for (auto &ri : r) norm+=ri.v*ri.v;
                    // Backtrack the *same* backward-Euler endpoint. Never
                    // advance plastic history on a rejected Newton iterate.
                    if (iter>1 && (norm >= merit || x[3].v<=0)) {
                        alpha*=.5;
                        if (alpha<1.e-10) return false;
                        for (int i=0;i<4;++i) x[i].v=previous[i]+alpha*change[i];
                        continue;
                    }
                    merit=norm;
                    alpha=1;
                }
                if (!solve<1>(r, dx))
                    return false;
                for (int i = 0; i < 4; ++i) {
                    previous[i]=x[i].v;
                    change[i]=dx[i][0];
                    x[i].v += dx[i][0];
                    if (!(std::abs(x[i].v) < 1))
                        return false;
                }
                if (!Barlat && !(x[3].v > 0))
                    return false;
                continue;
            }
            if (Tangent)
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 3; ++j)
                        dx[i][j] = -r[i].d[4 + j];
            // Check the same final Jacobian pivots even without a tangent.
            if (!solve<Tangent ? 3 : 0>(r, dx))
                return false;
        }
        // Keep large elastic distortions, large plastic steps and severely
        // ill-conditioned charts on the general 3D stability-checked path.
        if (Barlat && !elastic && !(x[3].v>0)) return false;
        if (!Barlat && !(std::abs(m.v - 1) + std::hypot(d.v, s.v) < .025 && x[3].v < .025 && g[0] + g[1] < 8 &&
              G.det().v > .125 && old[8] > .25 && old[8] < 4))
            return false;
        // P=T S; dP = dT S + T dS. S includes the plastic correction.
        Mat S;
        if (Tangent) {
            S = pull_back(inv, C, M);
        } else {
            // No further local solve: skip derivatives of the stress pullback.
            auto value = pull_back(values(inv), values(C), values(M));
            S = {value.a, value.b, value.c, value.d};
        }
        Dual stress[2][2] = {{S.a, S.b}, {S.c, S.d}};
        for (int i = 0; i < 6; ++i) {
            int row = i / 2, col = i % 2;
            Dual p = t[3 * row] * stress[0][col] + t[3 * row + 1] * stress[1][col];
            out[i] = p.v;
            if (!Tangent)
                continue;
            double a[3];
            for (int j = 0; j < 3; ++j) {
                a[j] = p.d[4 + j];
                for (int b = 0; b < 4; ++b)
                    a[j] += p.d[b] * dx[b][j];
            }
            for (int j = 0; j < 6; ++j) {
                int k = j / 2, b = j % 2;
                out[6 + i * 6 + j] = (row == k ? stress[b][col].v : 0) + 2 * t[3 * k + b] * a[b] +
                                     t[3 * k + 1 - b] * a[2];
            }
        }
        double f33 = old[8] * std::exp(-2 * mean.v);
        double state[] = {fp.a.v, fp.b.v, 0, fp.c.v, fp.d.v, 0, 0, 0, f33, old[9] + x[3].v};
        std::copy_n(state, 10, out + offset);
        out[offset + 10] = f33 * std::exp(-l.nu / (1 - l.nu) * area.v) / std::sqrt(G.det().v);
        for (int i = 0; i < offset + 11; ++i)
            if (!std::isfinite(out[i]))
                return false;
        return out[offset + 10] > 0;
    }
    return false;
}

struct Buffer {
    Py_buffer view{};
    ~Buffer() {
        if (view.obj)
            PyBuffer_Release(&view);
    }
    bool load(PyObject *obj, bool write = false) {
        if (PyObject_GetBuffer(
                obj, &view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS | (write ? PyBUF_WRITABLE : 0)) < 0)
            return false;
        if (std::strcmp(view.format, "d") || view.itemsize != sizeof(double) ||
            reinterpret_cast<uintptr_t>(view.buf) % alignof(double)) {
            PyErr_SetString(PyExc_ValueError, "Expected aligned native doubles.");
            return false;
        }
        return true;
    }
    Py_ssize_t size() const { return view.len / sizeof(double); }
    double *data() const { return static_cast<double *>(view.buf); }
};

template<bool Barlat>
PyObject *batch(PyObject *, PyObject *args) {
    PyObject *obj[5];
    Law l{};
    if (!PyArg_ParseTuple(args, "OOOOOdddddd", &obj[0], &obj[1], &obj[2], &obj[3], &obj[4], &l.E,
                          &l.nu, &l.A, &l.B, &l.H, &l.S))
        return nullptr;
    if (Barlat && !(0 < l.A && l.A < 2 && l.B > 0 && l.H > 0 && (l.S==6 || l.S==8))) {
        PyErr_SetString(PyExc_ValueError, "Invalid Barlat-Lian coefficients or exponent.");
        return nullptr;
    }
    Buffer buf[5];
    for (int i = 0; i < 5; ++i)
        if (!buf[i].load(obj[i], i == 4))
            return nullptr;
    l.ep = buf[2].data();
    l.sy = buf[3].data();
    l.n = buf[2].size();
    Py_ssize_t count = buf[0].size() / 9;
    if (l.n < 2 || buf[3].size() != l.n || buf[0].size() % 9 || buf[1].size() != 10 * count ||
        buf[4].size() % 53 || buf[4].size() / 53 != count) {
        PyErr_SetString(PyExc_ValueError, "Invalid Hill surface buffer lengths.");
        return nullptr;
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        double *out = buf[4].data() + 53 * i;
        if (!point<Barlat>(buf[0].data() + 9 * i, buf[1].data() + 10 * i, l, out))
            out[52] = 0;
    }
    Py_RETURN_NONE;
}

// S = [I, zI]. Compute w S^T p and optionally (w S^T A) S in the original
// layer order, without materializing 53 doubles per layer or dense GEMMs.
template<bool Tangent, bool CheckDerivative = Tangent>
static bool integrate(const double *g, const double *old, const double *z, const double *w,
                      Py_ssize_t layers, const Law &law, double *f, double *state,
                      double *force, double *tangent) {
    constexpr int offset = state_offset(CheckDerivative);
    std::fill_n(force,12,0.);
    if (Tangent) std::fill_n(tangent,144,0.);
    for (Py_ssize_t j=0; j<layers; ++j, f+=9, old+=10, state+=10) {
        double row[offset + 11], a[3], b[3];
        for (int i=0;i<3;++i) {
            a[i]=f[3*i]=g[2*i]+z[j]*g[6+2*i];
            b[i]=f[3*i+1]=g[2*i+1]+z[j]*g[7+2*i];
        }
        if (!point<false, CheckDerivative>(f,old,law,row)) return false;
        for (int i=0;i<3;++i) {
            int k=(i+1)%3, l=(i+2)%3;
            f[3*i+2]=(a[k]*b[l]-a[l]*b[k])*row[offset + 10];
        }
        std::copy_n(row+offset,10,state);
        for (int i=0;i<12;++i) {
            const double factor=i<6 ? w[j] : w[j]*z[j];
            force[i]+=factor*row[i%6];
            if (!Tangent) continue;
            for (int k=0;k<6;++k) {
                const double v=factor*row[6+6*(i%6)+k];
                tangent[12*i+k]+=v;
                tangent[12*i+k+6]+=v*z[j];
            }
        }
    }
    return true;
}

// Only rows marked complete may be read. A rejected layer invalidates
// its entire section, never the other independent sections in the block.
template<bool Tangent>
PyObject *sections(PyObject *, PyObject *args) {
    PyObject *obj[10];
    Law l{};
    const bool parsed = Tangent
        ? PyArg_ParseTuple(args,"OOOOOOOOOOdddddd",&obj[0],&obj[1],&obj[2],&obj[3],&obj[4],
            &obj[5],&obj[6],&obj[7],&obj[8],&obj[9],&l.E,&l.nu,&l.A,&l.B,&l.H,&l.S)
        : PyArg_ParseTuple(args,"OOOOOOOOOdddddd",&obj[0],&obj[1],&obj[2],&obj[3],&obj[4],
            &obj[5],&obj[6],&obj[7],&obj[8],&l.E,&l.nu,&l.A,&l.B,&l.H,&l.S);
    if (!parsed)
        return nullptr;
    Buffer b[10];
    for (int i=0;i<(Tangent ? 10 : 9);++i)
        if (!b[i].load(obj[i],i>=6)) return nullptr;
    l.ep=b[2].data(); l.sy=b[3].data(); l.n=b[2].size();
    const Py_ssize_t n=b[0].size()/12, layers=b[4].size();
    if (l.n<2 || b[3].size()!=l.n || layers<2 || b[5].size()!=layers ||
        b[0].size()%12 || b[8].size()!=12*n ||
        (Tangent && (b[9].size()%144 || b[9].size()/144!=n)) ||
        b[1].size()%10 || b[1].size()/10%layers || b[1].size()/10/layers!=n ||
        b[6].size()/9!=b[1].size()/10 || b[6].size()%9 || b[7].size()!=b[1].size()) {
        PyErr_SetString(PyExc_ValueError,"Invalid Hill section buffer lengths.");
        return nullptr;
    }
    PyObject *mask=PyBytes_FromStringAndSize(nullptr,n);
    if (!mask) return nullptr;
    char *valid=PyBytes_AS_STRING(mask);
    // If even E squared can overflow, the stress may be finite while the
    // derivative is not. Preserve the full point admission check in that
    // exceptional range, still without assembling a section tangent.
    const auto integrate_row = !Tangent && l.E > std::sqrt(DBL_MAX)
        ? integrate<false, true> : integrate<Tangent>;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i=0;i<n;++i)
        valid[i]=integrate_row(b[0].data()+12*i,b[1].data()+10*i*layers,b[4].data(),b[5].data(),
                     layers,l,b[6].data()+9*i*layers,b[7].data()+10*i*layers,
                     b[8].data()+12*i,Tangent ? b[9].data()+144*i : nullptr);
    Py_END_ALLOW_THREADS
    return mask;
}

PyMethodDef methods[] = {{"batch", batch<false>, METH_VARARGS, nullptr},
                         {"_q4_create",afm_q4::invoke<afm_q4::create>,METH_VARARGS,nullptr},
                         {"_q4_run",afm_q4::invoke<afm_q4::run>,METH_VARARGS,nullptr},
                         {"_q4_summary",afm_q4::invoke<afm_q4::summary>,METH_VARARGS,nullptr},
                         {"_q4_snapshot",afm_q4::invoke<afm_q4::snapshot>,METH_VARARGS,nullptr},
                         {"_q4_restore",afm_q4::invoke<afm_q4::restore>,METH_VARARGS,nullptr},
                         {"_q4_probe",afm_q4::invoke<afm_q4::probe>,METH_VARARGS,nullptr},
                         {"_section_mask", sections<true>, METH_VARARGS, nullptr},
                         {"_section_force_mask", sections<false>, METH_VARARGS, nullptr},
                         {"barlat", batch<true>, METH_VARARGS, nullptr},
                         {nullptr, nullptr, 0, nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_hill_surface", nullptr, -1, methods};
} // namespace
PyMODINIT_FUNC PyInit__hill_surface() { return PyModule_Create(&module); }
