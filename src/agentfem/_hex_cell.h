/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * One Hex8 cell. Callers own geometry admission, output checks and commit.
 * Keep this arithmetic independent of Python, threads and storage layouts.
 */
#ifndef AGENTFEM_HEX_CELL_H
#define AGENTFEM_HEX_CELL_H
#include <math.h>

#if defined(__CUDACC__)
#define AFM_CELL static __host__ __device__ inline
#else
#define AFM_CELL static inline
#endif

AFM_CELL void body_cofactor(const double *f, double *c) {
    c[0]=f[4]*f[8]-f[7]*f[5]; c[1]=f[5]*f[6]-f[8]*f[3]; c[2]=f[3]*f[7]-f[6]*f[4];
    c[3]=f[7]*f[2]-f[1]*f[8]; c[4]=f[8]*f[0]-f[2]*f[6]; c[5]=f[6]*f[1]-f[0]*f[7];
    c[6]=f[1]*f[5]-f[4]*f[2]; c[7]=f[2]*f[3]-f[5]*f[0]; c[8]=f[0]*f[4]-f[3]*f[1];
}

AFM_CELL int body_cell(const double *f,const double *s,const double *u,const double *g,
 const double *gamma,double volume,double coefficient,double *p,double *force,double *energy_out) {
        double c[9],modes[12]={0};body_cofactor(f,c);
        double determinant=(f[0]*c[0]+f[3]*c[3])+f[6]*c[6];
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

#undef AFM_CELL
#endif
