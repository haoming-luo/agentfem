/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Two independent points per vector. Same right-stretch roots and log series
 * as constitutive/native/polar_wider.f90. No reassociation across a dot
 * product, no extrapolation of state and no shorter convergence test.
 */
#if (defined(__clang__) || defined(__GNUC__)) && (defined(__aarch64__) || defined(__SSE2__))
#define AFM_PAIRED_HISTORY 1
typedef double Lane __attribute__((vector_size(16)));
typedef long long Mask __attribute__((vector_size(16)));
typedef struct { Lane a[9]; } PairMatrix;
#define PAIR_INLINE static inline __attribute__((always_inline))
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
    Lane s={0.,0.};
    EACH_ENTRY s+=x.a[TRANSPOSED(i)]*x.a[TRANSPOSED(i)];
    return (Lane){sqrt(s[0]),sqrt(s[1])};
}
PAIR_INLINE Mask pair_small(PairMatrix x) { return pair_norm(x)<=16.*DBL_EPSILON; }
PAIR_INLINE int pair_both(Mask mask) { return (mask[0]&mask[1])!=0; }
PAIR_INLINE PairMatrix pair_identity(void) {
    PairMatrix eye={0};
    eye.a[0]=eye.a[4]=eye.a[8]=(Lane){1.,1.};
    return eye;
}
PAIR_INLINE PairMatrix pair_correct(PairMatrix e) {
    PairMatrix eye=pair_identity();
    EACH_ENTRY e.a[i]=eye.a[i]-e.a[i]*.5;
    return e;
}
/* Freeze each lane at its own stopping iteration. */
PAIR_INLINE PairMatrix pair_keep(Mask done, PairMatrix x, PairMatrix y) {
    EACH_ENTRY x.a[i]=(Lane)((done&(Mask)x.a[i])|(~done&(Mask)y.a[i]));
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
    Lane tol=DBL_EPSILON*(Lane){fmax(DBL_MIN,r[0]),fmax(DBL_MIN,r[1])};
    *ok &= r<.05;
    if(!pair_both(*ok)){
        PairMatrix zero={0};
        sum=power=b=pair_keep(*ok,b,zero);
        for(int i=0;i<2;i++)if(!(*ok)[i])r[i]=rp[i]=0.;
    }
    Mask done={0,0};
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

typedef void (*polar_increment_fn)(int,const double*,const double*,double*,double*,double*,int*);
typedef void (*history_update_fn)(int,const double*,const double*,const double*,double*,double*,
                                  double*,double*,double*,double*,double*,double*,double*);
typedef struct {
    polar_increment_fn reference;
    history_update_fn update;
} HistoryFunctions;

static const int history_slot[6]={0,4,8,1,5,2};
static const int history_symmetric[9]={0,3,5,3,1,4,5,4,2};

static void history_increment_pair(polar_increment_fn reference,
        const double *old, const double *current, double *strain, double *frame,
        int *status, const double *prior, double *saved) {
    PairMatrix a,b,u,v,unused,r,root,inverse;
    EACH_ENTRY {
        a.a[i]=(Lane){old[i],old[9+i]};
        b.a[i]=(Lane){current[i],current[9+i]};
    }
    Mask ok={-1,-1};
    /* A zero row marks a rejected lane. A positive-definite stretch has
     * positive U11. The caller checks the complete immutable F owner. */
    if(prior && prior[0]>0. && prior[6]>0.) {
        EACH_ENTRY {
            int k=history_symmetric[i];
            u.a[i]=(Lane){prior[k],prior[6+k]};
        }
    } else u=pair_polar(a,&unused,&ok);
    v=pair_polar(b,&r,&ok);
    pair_roots(u,&root,&inverse,&ok);
    PairMatrix delta=pair_mul(pair_mul(inverse,pair_sub(v,u)),inverse);
    PairMatrix logarithm=pair_log(delta,&ok);
    PairMatrix result=pair_sym(pair_mul(pair_mul(root,logarithm),inverse));
    for(int lane=0;lane<2;lane++) {
        int offset=lane*9;
        if(!ok[lane]) {
            double tmp[9];
            reference(1,old+offset,current+offset,strain+offset,tmp,frame+offset,status+lane);
            memset(saved+6*lane,0,6*sizeof(double));
        } else {
            status[lane]=0;
            EACH_ENTRY {
                strain[offset+i]=result.a[TRANSPOSED(i)][lane];
                frame[offset+i]=r.a[i][lane];
            }
            for(int j=0;j<6;j++)saved[6*lane+j]=v.a[history_slot[j]][lane];
        }
    }
}
#undef TRANSPOSED
#undef PAIR_INLINE
#undef EACH_ENTRY

/* Fortran views the C row-major gradient as its transpose. Retain the
 * determinant expansion used by the material for midpoint density. */
static inline double history_det(const double *a) {
    return a[0]*(a[4]*a[8]-a[7]*a[5])-a[3]*(a[1]*a[8]-a[7]*a[2])
           +a[6]*(a[1]*a[5]-a[4]*a[2]);
}

/* Kinematics is point-local. Large batches with expensive repairs stage
 * 6 increments, 9 frame entries and density in the unfilled 24-entry
 * element-force tile. Its writer consumes these before producing forces. */
static void history_motion(HistoryFunctions functions, int n, const double *old,
        const double *current, double rho0, int *status, const double *prior,
        double *saved, double *de, double *r, double *rho) {
    for(int k=0;k<n;k+=2) {
        double strain[18];
        if(k+1<n) {
            history_increment_pair(functions.reference,old+9*k,current+9*k,strain,
                                   r+9*k,status+k,prior?prior+6*k:NULL,saved+6*k);
        } else {
            double tmp[9];
            functions.reference(1,old+9*k,current+9*k,strain,tmp,r+9*k,status+k);
            memset(saved+6*k,0,6*sizeof(double));
        }
        for(int i=k;i<k+2 && i<n;i++) {
            double jmid=(history_det(old+9*i)+history_det(current+9*i))*.5;
            if(!(jmid>0.) || !isfinite(jmid)) { status[i]=2; jmid=1.; }
            rho[i]=rho0/jmid;
            for(int j=0;j<6;j++)
                de[n*j+i]=status[i]?0.:strain[9*(i-k)+history_slot[j]];
        }
    }
}

static void history_tile(HistoryFunctions functions, int n, int ns, double *scratch,
        const double *old, const double *current, const double *state,
        const double *props, double dt, double rho0, double *stress, double *next,
        double *work, int *status, const double *prior, double *saved, double *staged) {
    double *de=scratch, *so=de+6*n, *sn=so+6*n, *qo=sn+6*n, *qn=qo+ns*n;
    double *rho=qn+ns*n, *zero=rho+n, *r=zero+n, *en=r+9*n, *inn=en+n;
    if(staged) { de=staged; r=de+6*n; rho=r+9*n; }
    else history_motion(functions,n,old,current,rho0,status,prior,saved,de,r,rho);
    for(int i=0;i<n;i++) {
        zero[i]=0.;
        for(int j=0;j<6;j++) {
            so[n*j+i]=state[(ns+6)*i+ns+j];
            sn[n*j+i]=NAN;
        }
        for(int j=0;j<ns;j++) {
            qo[n*j+i]=state[(ns+6)*i+j];
            qn[n*j+i]=NAN;
        }
        en[i]=inn[i]=NAN;
    }
    functions.update(n,props,rho,&dt,de,so,qo,zero,zero,sn,qn,en,inn);
    for(int k=0;k<n;k++) {
        double temp[9];
        for(int i=0;i<9;i++) {
            double sum=0.;
            for(int j=0;j<3;j++)sum+=r[9*k+(i/3)*3+j]*sn[n*history_symmetric[j*3+i%3]+k];
            temp[i]=sum;
        }
        for(int i=0;i<9;i++) {
            double sum=0.;
            for(int j=0;j<3;j++)sum+=temp[(i/3)*3+j]*r[9*k+3*(i%3)+j];
            stress[k*9+i]=sum;
        }
        for(int j=0;j<ns;j++)next[(ns+6)*k+j]=qn[n*j+k];
        for(int j=0;j<6;j++)next[(ns+6)*k+ns+j]=sn[n*j+k];
        work[k]=rho0*en[k];
    }
}
#endif
