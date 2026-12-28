/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <float.h>
#include <math.h>

/* The production CPU adapter processes a pair of binary64 lanes.
 * Device qualification instantiates the identical equations for one point.
 * Only numeric primitives differ. Both adapters own their fallback policy. */
#ifdef AFM_SCALAR_HISTORY
typedef double Lane;
typedef int Mask;
#ifdef __CUDACC__
#define PAIR_INLINE static __device__ __forceinline__
#else
#define PAIR_INLINE static inline
#endif
PAIR_INLINE Lane lane_one(void) { return 1.; }
PAIR_INLINE void lane_clear_invalid(Mask ok,Lane *r,Lane *rp) {
    if(!ok)*r=*rp=0.;
}
PAIR_INLINE double lane_sqrt(double x) { return sqrt(x); }
PAIR_INLINE double lane_floor(double x) { return fmax(DBL_MIN,x); }
PAIR_INLINE int pair_both(Mask mask) { return mask!=0; }
PAIR_INLINE double lane_keep(Mask done,double x,double y) { return done?x:y; }
#else
typedef double Lane __attribute__((vector_size(16)));
typedef long long Mask __attribute__((vector_size(16)));
#define PAIR_INLINE static inline __attribute__((always_inline))
PAIR_INLINE Lane lane_one(void) { return (Lane){1.,1.}; }
PAIR_INLINE void lane_clear_invalid(Mask ok,Lane *r,Lane *rp) {
    for(int i=0;i<2;i++)if(!ok[i])(*r)[i]=(*rp)[i]=0.;
}
PAIR_INLINE Lane lane_sqrt(Lane x) { return (Lane){sqrt(x[0]),sqrt(x[1])}; }
PAIR_INLINE Lane lane_floor(Lane x) { return (Lane){fmax(DBL_MIN,x[0]),fmax(DBL_MIN,x[1])}; }
PAIR_INLINE int pair_both(Mask mask) { return (mask[0]&mask[1])!=0; }
PAIR_INLINE Lane lane_keep(Mask done,Lane x,Lane y) {
    return (Lane)((done&(Mask)x)|(~done&(Mask)y));
}
#endif
typedef struct { Lane a[9]; } PairMatrix;
#define EACH_ENTRY for(int i=0;i<9;i++)
#define TRANSPOSED(i) ((i)%3*3+(i)/3)

PAIR_INLINE PairMatrix pair_mul(PairMatrix x, PairMatrix y) {
    PairMatrix z;
    EACH_ENTRY {
        int r=i/3*3, c=i%3;
        z.a[i]=(x.a[r]*y.a[c]+x.a[r+1]*y.a[c+3])+x.a[r+2]*y.a[c+6];
    }
    return z;
}
/* Both halves of R^T R have exactly the same products, in the same
 * order. Do not apply this shortcut to R^T F or to rounded powers. */
PAIR_INLINE PairMatrix pair_gram(PairMatrix r) {
    PairMatrix g;
    for(int i=0;i<3;i++)for(int j=i;j<3;j++) {
        g.a[3*i+j]=(r.a[i]*r.a[j]+r.a[i+3]*r.a[j+3])+r.a[i+6]*r.a[j+6];
        if(i!=j)g.a[3*j+i]=g.a[3*i+j];
    }
    return g;
}
PAIR_INLINE PairMatrix pair_sub(PairMatrix x, PairMatrix y) {
    EACH_ENTRY x.a[i]-=y.a[i];
    return x;
}
PAIR_INLINE PairMatrix pair_transpose(PairMatrix x) {
    PairMatrix y;
    EACH_ENTRY y.a[i]=x.a[TRANSPOSED(i)];
    return y;
}
PAIR_INLINE PairMatrix pair_sym(PairMatrix x) {
    PairMatrix y;
    EACH_ENTRY y.a[i]=(x.a[i]+x.a[TRANSPOSED(i)])*.5;
    return y;
}
PAIR_INLINE Lane pair_norm(PairMatrix x) {
    Lane s={0};
    EACH_ENTRY s+=x.a[TRANSPOSED(i)]*x.a[TRANSPOSED(i)];
    return lane_sqrt(s);
}
PAIR_INLINE Mask pair_small(PairMatrix x) { return pair_norm(x)<=16.*DBL_EPSILON; }
PAIR_INLINE PairMatrix pair_identity(void) {
    PairMatrix eye={0};
    eye.a[0]=eye.a[4]=eye.a[8]=lane_one();
    return eye;
}
PAIR_INLINE PairMatrix pair_correct(PairMatrix e) {
    PairMatrix eye=pair_identity();
    EACH_ENTRY e.a[i]=eye.a[i]-e.a[i]*.5;
    return e;
}
/* Freeze each lane at its own stopping iteration. */
PAIR_INLINE PairMatrix pair_keep(Mask done, PairMatrix x, PairMatrix y) {
    EACH_ENTRY x.a[i]=lane_keep(done,x.a[i],y.a[i]);
    return x;
}

PAIR_INLINE PairMatrix pair_polar(PairMatrix f, PairMatrix *frame, Mask *ok) {
    PairMatrix r=f, eye=pair_identity();
    PairMatrix e=pair_sub(pair_gram(r),eye);
    Lane *a=f.a;
    Lane det=a[0]*(a[4]*a[8]-a[5]*a[7])-a[1]*(a[3]*a[8]-a[5]*a[6])
            +a[2]*(a[3]*a[7]-a[4]*a[6]);
    *ok &= (pair_norm(e)<.75) & (det>0.);
    /* An inadmissible lane must not grow without bound while its
     * neighbour iterates. The scalar reference will decide that point. */
    if(!pair_both(*ok)){
        r=f=pair_keep(*ok,f,eye);
        e=pair_sub(pair_gram(r),eye);
    }
    for(int j=0;j<7;j++) {
        Mask done=pair_small(e);
        if(pair_both(done))break;
        r=pair_keep(done,r,pair_mul(r,pair_correct(e)));
        e=pair_sub(pair_gram(r),eye);
    }
    PairMatrix u=pair_sym(pair_mul(pair_transpose(r),f));
    *ok &= pair_small(e)&pair_small(pair_sub(pair_mul(r,u),f));
    *frame=r;
    return pair_both(*ok)?u:pair_keep(*ok,u,eye);
}

PAIR_INLINE void pair_roots(PairMatrix u, PairMatrix *root, PairMatrix *inverse, Mask *ok) {
    PairMatrix eye=pair_identity(), y=u, z=eye;
    PairMatrix e=pair_sub(y,eye);
    for(int j=0;j<7;j++) {
        Mask done=pair_small(e);
        if(pair_both(done))break;
        PairMatrix t=pair_correct(e);
        y=pair_keep(done,y,pair_mul(y,t));
        z=pair_keep(done,z,pair_mul(t,z));
        e=pair_sub(pair_mul(z,y),eye);
    }
    *ok &= pair_small(e)&pair_small(pair_sub(pair_mul(y,y),u));
    *root=y;
    *inverse=z;
}

/* Use only the existing small-radius series; let the original Fortran
 * routine handle the spectral branch. Near a tail decision, different
 * groupings of integer powers can change the stopping iteration. */
PAIR_INLINE PairMatrix pair_log(PairMatrix a, Mask *ok) {
    PairMatrix b=pair_sym(a), sum=b, power=b;
    Lane r=pair_norm(b), rp=r*r;
    Lane tol=DBL_EPSILON*lane_floor(r);
    *ok &= r<.05;
    if(!pair_both(*ok)){
        PairMatrix zero={0};
        sum=power=b=pair_keep(*ok,b,zero);
        lane_clear_invalid(*ok,&r,&rp);
    }
    Mask done={0};
    for(int j=2;j<=16;j++) {
        power=pair_mul(power,b);
        PairMatrix next;
        EACH_ENTRY next.a[i]=sum.a[i]+power.a[i]/(j%2?(double)j:-(double)j);
        sum=pair_keep(done,sum,next);
        rp*=r;
        Lane tail=rp/((j+1.)*(1.-r));
        *ok &= done | (tail<tol*(1.-64.*DBL_EPSILON)) | (tail>tol*(1.+64.*DBL_EPSILON));
        done |= tail<=tol;
        if(pair_both(done))break;
    }
    *ok &= done;
    return pair_sym(sum);
}

PAIR_INLINE PairMatrix history_stretch_increment(PairMatrix u, PairMatrix b,
        PairMatrix *v, PairMatrix *r, Mask *ok) {
    PairMatrix root,inverse;
    *v=pair_polar(b,r,ok);
    pair_roots(u,&root,&inverse,ok);
    PairMatrix delta=pair_mul(pair_mul(inverse,pair_sub(*v,u)),inverse);
    PairMatrix logarithm=pair_log(delta,ok);
    return pair_sym(pair_mul(pair_mul(root,logarithm),inverse));
}

#undef TRANSPOSED
#undef PAIR_INLINE
#undef EACH_ENTRY
