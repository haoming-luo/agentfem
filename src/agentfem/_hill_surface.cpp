// SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
// SPDX-License-Identifier: Apache-2.0
// Hill48 plane stress for material axes aligned with the reference surface.
// Solve the same exponential return, eliminating thickness analytically.
// The local unknowns are D11,D22,D12 and dp. Differentiate through the
// converged equations w.r.t. the three entries of the surface metric.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
struct Dual {
    double v, d[7];
    Dual(double value = 0, int i = -1) : v(value), d{} {
        if (i >= 0)
            d[i] = 1;
    }
};
Dual operator+(const Dual &a, const Dual &b) {
    Dual c(a.v + b.v);
    for (int i = 0; i < 7; ++i)
        c.d[i] = a.d[i] + b.d[i];
    return c;
}
Dual operator-(const Dual &a, const Dual &b) {
    Dual c(a.v - b.v);
    for (int i = 0; i < 7; ++i)
        c.d[i] = a.d[i] - b.d[i];
    return c;
}
Dual operator*(const Dual &a, const Dual &b) {
    Dual c(a.v * b.v);
    for (int i = 0; i < 7; ++i)
        c.d[i] = a.d[i] * b.v + a.v * b.d[i];
    return c;
}
Dual operator/(const Dual &a, const Dual &b) {
    Dual c(a.v / b.v);
    for (int i = 0; i < 7; ++i)
        c.d[i] = (a.d[i] - c.v * b.d[i]) / b.v;
    return c;
}
Dual chain(const Dual &a, double value, double slope) {
    Dual c(value);
    for (int i = 0; i < 7; ++i)
        c.d[i] = slope * a.d[i];
    return c;
}
Dual expd(const Dual &a) {
    double e = std::exp(a.v);
    return chain(a, e, e);
}
Dual logd(const Dual &a) { return chain(a, std::log(a.v), 1 / a.v); }
Dual root(const Dual &a) {
    double r = std::sqrt(a.v);
    return chain(a, r, .5 / r);
}

struct Mat {
    Dual a, b, c, d;
    Mat transpose() const { return {a, c, b, d}; }
    Dual det() const { return a * d - b * c; }
    Mat inverse() const {
        Dual h = 1 / det();
        return {d * h, 0 - b * h, 0 - c * h, a * h};
    }
    Mat operator*(const Mat &m) const {
        return {a * m.a + b * m.c, a * m.b + b * m.d, c * m.a + d * m.c, c * m.b + d * m.d};
    }
};

// Four equations, up to three right hand sides, partial pivoting.
bool solve(const Dual r[4], double b[4][3], int nrhs) {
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
            std::swap(b[p], b[k]);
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
    Dual strength(Dual p) const {
        auto k = std::upper_bound(ep, ep + n, p.v) - ep;
        if (k == 0 || k == n)
            return sy[k == 0 ? 0 : n - 1];
        double slope = (sy[k] - sy[k - 1]) / (ep[k] - ep[k - 1]);
        return chain(p, sy[k - 1] + (p.v - ep[k - 1]) * slope, slope);
    }
};

bool point(const double *t, const double *old, const Law &l, double *out) {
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
    for (int iter = 0; iter < 20; ++iter) {
        // exp(D) = exp(mean) [cosh(r) I + sinhc(r) dev D].
        Dual mean = .5 * (x[0] + x[1]), h = .5 * (x[0] - x[1]), u = h * h + x[2] * x[2];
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
        Mat fp = Mat{e * (ch + h * sc), e * sc * x[2], e * sc * x[2], e * (ch - h * sc)} * base;
        Mat inv = fp.inverse(), C = inv.transpose() * G * inv;
        // 2D Hencky stress. atanh(sqrt(v))/sqrt(v) is regular at
        // repeated stretches. M33=0 determines log(elastic thickness).
        Dual m = .5 * (C.a + C.d), d = .5 * (C.a - C.d), s = .5 * (C.b + C.c);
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
        Dual area = .5 * logd(C.det());
        Dual pressure = (.5 * l.E / (1 - l.nu)) * area;
        Dual shear = (.5 * l.E / (1 + l.nu)) * k / m;
        Mat M{pressure + shear * d, shear * s, shear * s, pressure - shear * d};
        Dual n1 = l.A * M.a + l.H * M.d, n2 = l.H * M.a + l.B * M.d;
        Dual q2 = M.a * n1 + M.d * n2 + l.S * M.b * M.b;
        Dual sy = l.strength(old[9] + x[3]);
        if (!std::isfinite(q2.v) || !(sy.v > 0))
            return false;
        double yield_limit = sy.v + std::max(sy.v * 1e-12, 16 * DBL_EPSILON * l.E);
        bool elastic = iter == 0 && q2.v <= yield_limit * yield_limit;
        double dx[4][3] = {};
        if (!elastic) {
            if (!(q2.v > 0))
                return false;
            Dual q = root(q2);
            Dual r[4] = {x[0] - x[3] * n1 / q, x[1] - x[3] * n2 / q,
                         x[2] - x[3] * (.5 * l.S) * M.b / q, (q - sy) / l.E};
            double err = 0;
            for (int i = 0; i < 4; ++i) {
                if (!std::isfinite(r[i].v))
                    return false;
                err = std::max(err, std::abs(r[i].v));
                dx[i][0] = -r[i].v;
            }
            if (iter == 0 || err > 8 * DBL_EPSILON) {
                if (!solve(r, dx, 1))
                    return false;
                for (int i = 0; i < 4; ++i) {
                    x[i].v += dx[i][0];
                    if (!(std::abs(x[i].v) < 1))
                        return false;
                }
                if (!(x[3].v > 0))
                    return false;
                continue;
            }
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 3; ++j)
                    dx[i][j] = -r[i].d[4 + j];
            if (!solve(r, dx, 3))
                return false;
        }
        // Keep large elastic distortions, large plastic steps and severely
        // ill-conditioned charts on the general 3D stability-checked path.
        if (!(std::abs(m.v - 1) + std::hypot(d.v, s.v) < .025 && x[3].v < .025 && g[0] + g[1] < 8 &&
              G.det().v > .125 && old[8] > .25 && old[8] < 4))
            return false;
        // P=T S; dP = dT S + T dS. S includes the plastic correction.
        Mat S = inv * C.inverse() * M * inv.transpose();
        Dual stress[2][2] = {{S.a, S.b}, {S.c, S.d}};
        for (int i = 0; i < 6; ++i) {
            int row = i / 2, col = i % 2;
            Dual p = t[3 * row] * stress[0][col] + t[3 * row + 1] * stress[1][col];
            out[i] = p.v;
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
        std::copy_n(state, 10, out + 42);
        out[52] = f33 * std::exp(-l.nu / (1 - l.nu) * area.v) / std::sqrt(G.det().v);
        for (int i = 0; i < 53; ++i)
            if (!std::isfinite(out[i]))
                return false;
        return out[52] > 0;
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

PyObject *batch(PyObject *, PyObject *args) {
    PyObject *obj[5];
    Law l{};
    if (!PyArg_ParseTuple(args, "OOOOOdddddd", &obj[0], &obj[1], &obj[2], &obj[3], &obj[4], &l.E,
                          &l.nu, &l.A, &l.B, &l.H, &l.S))
        return nullptr;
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
        if (!point(buf[0].data() + 9 * i, buf[1].data() + 10 * i, l, out))
            out[52] = 0;
    }
    Py_RETURN_NONE;
}

PyMethodDef methods[] = {{"batch", batch, METH_VARARGS, nullptr}, {nullptr, nullptr, 0, nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_hill_surface", nullptr, -1, methods};
} // namespace
PyMODINIT_FUNC PyInit__hill_surface() { return PyModule_Create(&module); }
