/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * One Hex8 cell. Callers own geometry admission, output checks and commit.
 * Keep this arithmetic independent of Python, threads and storage layouts.
 */
#ifndef AGENTFEM_HEX_CELL_H
#define AGENTFEM_HEX_CELL_H
#include <math.h>
#include <stdint.h>

#if defined(__CUDACC__)
#define AFM_CELL static __host__ __device__ inline
#else
#define AFM_CELL static inline
#endif

/* Caller-owned results are distinct from each other and all inputs. */
#if defined(__cplusplus) || defined(_MSC_VER)
#define AFM_OUT __restrict
#else
#define AFM_OUT restrict
#endif

AFM_CELL void body_cofactor(const double *f, double *c) {
    c[0]=f[4]*f[8]-f[7]*f[5]; c[1]=f[5]*f[6]-f[8]*f[3]; c[2]=f[3]*f[7]-f[6]*f[4];
    c[3]=f[7]*f[2]-f[1]*f[8]; c[4]=f[8]*f[0]-f[2]*f[6]; c[5]=f[6]*f[1]-f[0]*f[7];
    c[6]=f[1]*f[5]-f[4]*f[2]; c[7]=f[2]*f[3]-f[5]*f[0]; c[8]=f[0]*f[4]-f[3]*f[1];
}

AFM_CELL double body_geometry(const double *f, double *c) {
    body_cofactor(f,c);
    return (f[0]*c[0]+f[3]*c[3])+f[6]*c[6];
}

AFM_CELL int body_force(const double *c,double determinant,const double *s,const double *u,const double *g,
 const double *gamma,double volume,double coefficient,double *AFM_OUT p,double *AFM_OUT force,double *AFM_OUT energy_out) {
        double modes[12]={0};
        if(!(determinant>0) || !isfinite(determinant) || !(volume>0) || coefficient<0) return 0;
        for(int i=0;i<3;i++)for(int j=0;j<3;j++) {
            double v=0;for(int h=0;h<3;h++)v+=s[3*i+h]*c[3*h+j];p[3*i+j]=v;
        }
        for(int a=0;a<8;a++)for(int m=0;m<4;m++)for(int i=0;i<3;i++)
            modes[3*m+i]+=gamma[4*a+m]*u[3*a+i];
        double energy=0;for(int m=0;m<4;m++)for(int i=0;i<3;i++)energy+=modes[3*m+i]*modes[3*m+i];
        *energy_out=.5*coefficient*energy;
        for(int a=0;a<8;a++)for(int i=0;i<3;i++) {
            double v=0,hg=0;
            for(int j=0;j<3;j++)v+=g[3*a+j]*p[3*i+j];
            for(int m=0;m<4;m++)hg+=gamma[4*a+m]*modes[3*m+i];
            force[3*a+i]=volume*v+coefficient*hg;
        }
    return 1;
}

AFM_CELL int body_cell(const double *f,const double *s,const double *u,const double *g,
 const double *gamma,double volume,double coefficient,double *p,double *force,double *energy_out) {
    double c[9], det=body_geometry(f,c);
    return body_force(c,det,s,u,g,gamma,volume,coefficient,p,force,energy_out);
}

/* The same geometry drives both forces. Conditioning failure applies to
 * the viscosity conversion only: the caller retains its exact fallback. */
AFM_CELL void hex_bulk_cell(const double*c,double det,const double*f,const double*g,const double*v,const double*m,
 const double*volume,const double*rho,const double*speed,const double*length,
 const double*linear,const double*quadratic,double*AFM_OUT force,double*AFM_OUT power,double*AFM_OUT rate,
 double*AFM_OUT pressure,double*AFM_OUT bound,int*status) {
  double grad[24],scale=0;
  for(int j=0;j<9;j++)scale=fmax(scale,fabs(f[j]));
  status[0]=0;
  if(!(det>1e-9*scale*scale*scale)){status[0]=1;return;}
  /* Independent node transforms can vectorize; keep the two reductions
   * in node/component order for reproducible work and stability bounds. */
  for(int a=0;a<8;a++)for(int i=0;i<3;i++){
    double value=0;
    for(int j=0;j<3;j++)value+=c[3*i+j]*g[3*a+j];
    grad[3*a+i]=value/det;
  }
  double div=0, norm=0;
  for(int a=0;a<8;a++){
    double square=0;
    for(int i=0;i<3;i++){
      div+=grad[3*a+i]*v[3*a+i];
      square+=grad[3*a+i]*grad[3*a+i];
    }
    norm+=square/m[a];
  }
  rate[0]=div;bound[0]=norm;
  double compression=fmin(rate[0],0),ql=quadratic[0]*length[0];
  pressure[0]=rho[0]*linear[0]*speed[0]*length[0]*rate[0]-rho[0]*(ql*compression)*(ql*compression);
  double eta=rho[0]*linear[0]*speed[0]*length[0]-2*rho[0]*ql*ql*compression;
  double current=volume[0]*det;
  for(int j=0;j<24;j++)force[j]=current*pressure[0]*grad[j];
  power[0]=current*pressure[0]*rate[0];bound[0]*=current*eta;
}

AFM_CELL void hex_mean_gradient(const double *uk,const double *gk,double *fk) {
  /* Keep node order in every dot product. Independent columns can
   * share the same nodal load without reassociating a sum. */
  for(int i=0;i<3;i++){
   double v[3]={0};
   for(int a=0;a<8;a++)for(int j=0;j<3;j++)v[j]+=uk[3*a+i]*gk[3*a+j];
   for(int j=0;j<3;j++)fk[3*i+j]=v[j]+(i==j);
  }
}

/* Same adjacent-pair tree as the reference, including padding at length 3. */
AFM_CELL double sum_eight(const double *v) {
    return ((v[0]+v[1])+(v[2]+v[3]))+((v[4]+v[5])+(v[6]+v[7]));
}

AFM_CELL double sum_hex_components(const double *v) {
    return (sum_eight(v)+sum_eight(v+8))+(sum_eight(v+16)+0.);
}

/* Combine the two force contributions only after measuring the
 * damping work. Keep the reduction order shared with the CPU reference. */
AFM_CELL void hex_add_damping(const double *du,const double *damping,double *force,
                             double *work,double *absolute) {
    double products[24],magnitudes[24];
    for(int c=0;c<24;c++) {
        products[c]=du[c]*damping[c];
        magnitudes[c]=fabs(products[c]);
        force[c]+=damping[c];
    }
    *work=sum_hex_components(products);
    *absolute=sum_hex_components(magnitudes);
}

/* Stable inverse incidence, with one writer per node on host and device.
 * Traverse in the supplied order, including repeated node contributions. */
AFM_CELL int hex_node_force(const int32_t *entries,int32_t first,int32_t stop,
                            int64_t count,const double *force,const double *extra,double *out) {
    if(first<0 || stop<first || stop>count)return 0;
    double sum[3]={0};
    for(int32_t k=first;k<stop;k++) {
        int64_t p=entries[k];
        if(p<0 || p>=count)return 0;
        for(int d=0;d<3;d++) {
            double a=force[3*p+d];
            sum[d]+=extra?a+extra[3*p+d]:a;
        }
    }
    if(!isfinite(sum[0]) || !isfinite(sum[1]) || !isfinite(sum[2]))return 0;
    for(int d=0;d<3;d++)out[d]=sum[d];
    return 1;
}

#undef AFM_OUT
#undef AFM_CELL
#endif
