/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Two independent points per vector. Same right-stretch roots and log series
 * as constitutive/native/polar_wider.f90. No reassociation across a dot
 * product, no extrapolation of state and no shorter convergence test.
 */
#if (defined(__clang__) || defined(__GNUC__)) && (defined(__aarch64__) || defined(__SSE2__))
#define AFM_PAIRED_HISTORY 1
#include "_history_motion.h"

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
    PairMatrix a,b,u,v,unused,r;
    for(int i=0;i<9;i++) {
        a.a[i]=(Lane){old[i],old[9+i]};
        b.a[i]=(Lane){current[i],current[9+i]};
    }
    Mask ok={-1,-1};
    /* A zero row marks a rejected lane. A positive-definite stretch has
     * positive U11. The caller checks the complete immutable F owner. */
    if(prior && prior[0]>0. && prior[6]>0.) {
        for(int i=0;i<9;i++) {
            int k=history_symmetric[i];
            u.a[i]=(Lane){prior[k],prior[6+k]};
        }
    } else u=pair_polar(a,&unused,&ok);
    PairMatrix result=history_stretch_increment(u,b,&v,&r,&ok);
    for(int lane=0;lane<2;lane++) {
        int offset=lane*9;
        if(!ok[lane]) {
            double tmp[9];
            reference(1,old+offset,current+offset,strain+offset,tmp,frame+offset,status+lane);
            memset(saved+6*lane,0,6*sizeof(double));
        } else {
            status[lane]=0;
            for(int i=0;i<9;i++) {
                strain[offset+i]=result.a[i%3*3+i/3][lane];
                frame[offset+i]=r.a[i][lane];
            }
            for(int j=0;j<6;j++)saved[6*lane+j]=v.a[history_slot[j]][lane];
        }
    }
}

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
