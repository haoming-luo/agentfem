/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Keep the six products and their evaluation order identical for the
 * standalone and joined paths. 0: use LU, 1: resolved, 2: invalid.
 */
/* Sufficient orientation test, independent of the determinant used for J.
 * A large rotation is unresolved, not a reason to reject the cell. */
static inline char orientation_status(const double *f) {
    int finite=1; double radius=0.;
    for(int i=0;i<9;++i)finite &= isfinite(f[i]);
    for(int i=0;i<3;++i) {
        const double *row=f+3*i;
        double value=(fabs(row[0]-(i==0))+fabs(row[1]-(i==1)))+fabs(row[2]-(i==2));
        radius=fmax(radius,value);
    }
    return !finite ? 2 : (radius<.5 ? 1:0);
}

static inline void screened_jacobians(const double *f, Py_ssize_t count,
                                      double *out, char *status) {
    for(Py_ssize_t i=0;i<count;++i) {
        const double *a=f+9*i;int finite=1,tiny=0;
        for(int k=0;k<9;++k){finite &= isfinite(a[k]);tiny |= a[k]!=0. && fabs(a[k])<sqrt(DBL_MIN);}
        if(!finite){status[i]=2;out[i]=NAN;continue;}
        double t[6]={a[0]*a[4]*a[8],a[1]*a[5]*a[6],a[2]*a[3]*a[7],
                     a[2]*a[4]*a[6],a[1]*a[3]*a[8],a[0]*a[5]*a[7]};
        out[i]=t[0]+t[1]+t[2]-t[3]-t[4]-t[5];
        double absolute=0.;for(int k=0;k<6;++k)absolute+=fabs(t[k]);
        status[i]=(!isfinite(absolute)||!isfinite(out[i])||tiny||fabs(out[i])<=.01*absolute||absolute<DBL_MIN*128) ? 0:1;
    }
}
