/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Internal C ABI. The Python adapter validates arrays and batch extents.
 */
void hex_gradient(int n,const double*x,const double*u,const double*g,const double*radius,
 const int*edges,double*f,int*admitted) {
 for(int k=0;k<n;k++) {
  const double*uk=u+24*k,*gk=g+24*k;double*fk=f+9*k;
  for(int i=0;i<3;i++)for(int j=0;j<3;j++){
   double value=0;for(int a=0;a<8;a++)value+=uk[3*a+i]*gk[3*a+j];
   fk[3*i+j]=value+(i==j);
  }
  double upper=0,scale_x=0,scale_u=0;
  for(int d=0;d<3;d++){double maximum=0;
   for(int a=0;a<4;a++){double square=0;
    int i0=edges[d*8+a*2],i1=edges[d*8+a*2+1];
    for(int j=0;j<3;j++){double v=uk[3*i1+j]-uk[3*i0+j];square+=v*v;}
    maximum=fmax(maximum,square);
   }upper+=maximum;
  }
  for(int j=0;j<24;j++){scale_x=fmax(scale_x,fabs(x[24*k+j]));scale_u=fmax(scale_u,fabs(uk[j]));}
  double bound=sqrt(upper)+256*DBL_EPSILON*(scale_x+scale_u);
  admitted[k]=isfinite(bound)&&bound<radius[k];
 }
}

void hex_bulk_response(int n,const double*f,const double*g,const double*v,const double*m,
 const double*volume,const double*rho,const double*speed,const double*length,
 const double*linear,const double*quadratic,double*force,double*power,double*rate,
 double*pressure,double*bound,int*status) {
 for(int k=0;k<n;k++) {
  double c[9],det=body_geometry(f+9*k,c);
  hex_bulk_cell(c,det,f+9*k,g+24*k,v+24*k,m+8*k,volume+k,rho+k,speed+k,length+k,
                linear+k,quadratic+k,force+24*k,power+k,rate+k,pressure+k,bound+k,status+k);
 }
}
