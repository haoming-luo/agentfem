// SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>

namespace afm_q4 {

// Plane-stress, associated J2 in a corotating frame. Incremental stresses
// and accumulated plastic strain, not the finite-strain shell's Fp state.
struct J2 {
    double E, nu;
    const double *ep, *sy;
    int count;
};

struct Layer {
    double mean = 0, dev = 0, shear = 0, peeq = 0;
};

// Validate once when binding the owned table, before any point is advanced.
inline bool valid(const J2& a) {
    if (!(a.E > 0 && std::isfinite(a.E) && a.nu > -1 && a.nu < .5 &&
          a.count > 0 && a.ep && a.sy && a.ep[0] == 0 && a.sy[0] > 0))
        return false;
    for (int j = 0; j < a.count; ++j) {
        if (!std::isfinite(a.ep[j]) || !std::isfinite(a.sy[j])) return false;
        if (j && !(a.ep[j] > a.ep[j-1] && a.sy[j] >= a.sy[j-1])) return false;
    }
    return true;
}

// sigma11,22 = mean +/- dev. The yield metric is mean^2 + 3(dev^2 + shear^2).
// The associated flow gives two denominators in the backward Euler return:
//   mean = trial_mean * Y / (Y + K dp),   (dev,shear) use 3G instead of K.
// Y = Y(peeq + dp). The normalized yield residual decreases monotonically
// for the admitted hardening tables. Publish nothing until it converges.
inline bool update(const J2& law, const Layer& old, Layer& next,
                   double dex, double dey, double engineering_gamma,
                   double& plastic_work) {
    const double K = law.E / (2 * (1 - law.nu));
    const double G = law.E / (2 * (1 + law.nu));
    const double m = old.mean + K * (dex + dey);
    const double d = old.dev + G * (dex - dey);
    const double t = old.shear + G * engineering_gamma;
    const double M = m*m, D = 3*(d*d + t*t), q2 = M + D;
    const double p = old.peeq;
    if (!(p >= 0 && std::isfinite(p) && std::isfinite(q2))) return false;
    int i = int(std::upper_bound(law.ep, law.ep + law.count, p) - law.ep) - 1;
    auto slope = [&]() {
        return i + 1 == law.count ? 0. : (law.sy[i+1] - law.sy[i]) / (law.ep[i+1] - law.ep[i]);
    };
    double H = slope();
    const double y0 = law.sy[i] + H * (p - law.ep[i]);
    const int start=i;
    if (q2 <= y0*y0) {
        next = {m, d, t, p};
        plastic_work = 0;
        return true;
    }

    // Linearize at the elastic predictor. Re-evaluate Y and its slope on
    // each new segment, including the constant extrapolation after the table.
    const double q = std::sqrt(q2);
    double lo = 0, hi = q / std::min(K, 3*G);
    double dp = (q - y0) / (H + (M*K + D*(3*G)) / q2);
    for (int it = 0; it < 64; ++it) {
        const double end = p + dp;
        if (!std::isfinite(end)) return false;
        if (end < law.ep[i] || (i + 1 < law.count && end >= law.ep[i+1])) {
            i = int(std::upper_bound(law.ep, law.ep + law.count, end) - law.ep) - 1;
            H = slope();
        }
        const double y = law.sy[i] + H * (end - law.ep[i]);
        const double x = y + K*dp, z = y + (3*G)*dp;
        // Multiply through by x²z²: one division per Newton correction.
        const double xx = x*x, zz = z*z, scale = xx*zz;
        const double f = M*zz + D*xx - scale;
        if (!(scale > 0 && std::isfinite(scale) && std::isfinite(f))) return false;
        if (std::abs(f) <= 1.e-13 * scale) {
            // Integrate Y(p) dp exactly, including every crossed knot
            // and the constant tail. Y(end)*dp overstates hardening work.
            const double factor = y / z;
            double work=0., left=p, value=y0;
            for (int j=start+1;j<=i;++j) {
                work+=.5*(value+law.sy[j])*(law.ep[j]-left);
                left=law.ep[j];
                value=law.sy[j];
            }
            work+=.5*(value+y)*(start==i ? dp : end-left);
            if (!std::isfinite(work)) return false;
            next = {m*(y/x), d*factor, t*factor, end};
            plastic_work = work;
            return true;
        }
        if (f > 0) lo = dp; else hi = dp;
        const double b = (xx - M)*z*(H + 3*G) + (zz - D)*x*(H + K);
        const double estimate = b > 0 ? dp + .5*f/b : lo;
        dp = it < 8 && estimate > lo && estimate < hi ? estimate : .5*(lo+hi);
    }
    return false;
}

} // namespace afm_q4
