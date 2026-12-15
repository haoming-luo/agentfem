/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Generic Q1 arithmetic; uncertain predicates retain the reference fallback.
 */
#include <math.h>
#include <stdint.h>
#include <float.h>

/* Stream current bilinear faces, without expanding centered coordinates,
 * tangents or area arrays. Leave the global sums to the original reducer. */
int q1_flux_rows(int64_t n, const double *vertices, double *flux, double *scale) {
    double origin[3];
    for(int j=0;j<3;j++) {
        double lo=DBL_MAX,hi=-DBL_MAX;
        for(int64_t i=0;i<4*n;i++) {
            double x=vertices[3*i+j];
            lo=fmin(lo,x);hi=fmax(hi,x);
        }
        origin[j]=.5*(lo+hi);
    }
    for(int64_t i=0;i<n;i++,vertices+=12) {
        double center[3],a[3],b[3],area[3];
        for(int j=0;j<3;j++) {
            double x=vertices[j]-origin[j], y=vertices[3+j]-origin[j];
            double z=vertices[6+j]-origin[j], w=vertices[9+j]-origin[j];
            center[j]=((x+y)+z+w)*.25;
            a[j]=z-x; b[j]=w-y;
        }
        double dot=0.,cc=0.,aa=0.;
        for(int j=0;j<3;j++) {
            int r=(j+1)%3,s=(j+2)%3;
            area[j]=.5*(a[r]*b[s]-a[s]*b[r]);
            dot+=center[j]*area[j];
            cc+=center[j]*center[j];aa+=area[j]*area[j];
        }
        flux[i]=dot;
        scale[i]=sqrt(cc)*sqrt(aa);
        if(!isfinite(dot) || !isfinite(scale[i]))return 0;
    }
    return 1;
}

/* Only current Q1 geometry can supply the orientation, never the provider's
 * projected normal. The Python owner still decides the sign and ray fallback. */
int q1_normal_rows(int64_t nf,int64_t nq,int64_t n,const double *faces,
                   const int64_t *ids,const double *weights,const int64_t *rows,
                   double *normal,double *length,double *minimum_weight) {
    for(int64_t i=0;i<n;i++) {
        int64_t k=rows[i];
        if(k<0 || k>=nq || ids[k]<0 || ids[k]>=nf)return 0;
        const double *w=weights+4*k,*x=faces+12*ids[k];
        double u=w[1]+w[2],v=w[2]+w[3],dr[3],ds[3];
        for(int j=0;j<3;j++) {
            dr[j]=(1.-v)*(x[3+j]-x[j])+v*(x[6+j]-x[9+j]);
            ds[j]=(1.-u)*(x[9+j]-x[j])+u*(x[6+j]-x[3+j]);
        }
        double norm=0.;
        for(int j=0;j<3;j++) {
            int r=(j+1)%3,s=(j+2)%3;
            double a=dr[r]*ds[s]-dr[s]*ds[r];
            normal[3*i+j]=a;
            norm+=a*a;
        }
        if(!isfinite(norm))return 0;
        length[i]=sqrt(norm);
        minimum_weight[i]=fmin(fmin(w[0],w[1]),fmin(w[2],w[3]));
    }
    return 1;
}

/* The caller supplies the same mean translation as the array reference.
 * Stream the relative path budget and its roundoff scale in one traversal. */
static inline double relative_squared(const double *a, const double *t) {
    double x=a[0]-t[0], y=a[1]-t[1], z=a[2]-t[2];
    return (x*x+y*y)+z*z;
}

void q1_relative_motion(int64_t n, int64_t m, const double *s, const double *p,
                        const double *shift, double *travel, double *scale) {
    double extent=0., radius2=0.;
    for (int64_t i=0;i<m;i++,p+=3) {
        radius2=fmax(radius2,relative_squared(p,shift));
        for (int j=0;j<3;j++) extent=fmax(extent,fabs(p[j]));
    }
    double radius=sqrt(radius2);
    for (int64_t i=0;i<n;i++,s+=3) {
        travel[i]=sqrt(relative_squared(s,shift))+radius;
        scale[i]=fmax(extent,fmax(fabs(s[0]),fmax(fabs(s[1]),fabs(s[2]))));
    }
}

/* Keep the stronger of the two proven lower bounds. Keeping only the
 * current step's certificate would degrade future crossing checks. */
void q1_outside_box(int64_t n, const double *q, const double *lo, const double *hi,
                    double pad, const double *path, double *lower) {
    for (int64_t i=0;i<n;i++,q+=3) {
        double x=fmax(0.,fmax(lo[0]-q[0],q[0]-hi[0]));
        double y=fmax(0.,fmax(lo[1]-q[1],q[1]-hi[1]));
        double z=fmax(0.,fmax(lo[2]-q[2],q[2]-hi[2]));
        lower[i]=fmax(fmax(0.,path[i]),sqrt((x*x+y*y)+z*z)-pad);
    }
}

/* Parents precede children in TriangleSurfaceBVH. One reverse walk refits
 * every box from the new vertices. Never reuse a distance, sign or normal.
 * Strict comparison selects the second operand on ties (as in NumPy). */
int q1_refit_boxes(int64_t n, int64_t faces, const double *points,
                   const int64_t *left, const int64_t *right, const int64_t *facet,
                   double *lower, double *upper) {
    for (int64_t i=n; i-- > 0;) {
        int64_t f=facet[i];
        if (f>=0) {
            if (f>=faces) return 0;
            const double *p=points+9*f;
            for (int j=0;j<3;j++) {
                double a=p[j], b=p[j+3], c=p[j+6];
                double lo=a<b?a:b, hi=a>b?a:b;
                lower[3*i+j]=lo<c?lo:c;
                upper[3*i+j]=hi>c?hi:c;
            }
        } else {
            int64_t a=left[i], b=right[i];
            if (a<=i || b<=i || a>=n || b>=n) return 0;
            for (int j=0;j<3;j++) {
                double x=lower[3*a+j], y=lower[3*b+j];
                lower[3*i+j]=x<y?x:y;
                x=upper[3*a+j]; y=upper[3*b+j];
                upper[3*i+j]=x>y?x:y;
            }
        }
    }
    return 1;
}
static double dot(const double *a,const double *b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static void cross(const double*a,const double*b,double*c){c[0]=a[1]*b[2]-a[2]*b[1];c[1]=a[2]*b[0]-a[0]*b[2];c[2]=a[0]*b[1]-a[1]*b[0];}
static double box(const double*p,const double*lo,const double*hi){double s=0;for(int j=0;j<3;j++){double z=fmax(0,fmax(lo[j]-p[j],p[j]-hi[j]));s+=z*z;}return sqrt(s);}
/* Face-local counterpart of _facet_enclosures and the five Q1 support slabs.
 * The four basis weights at the centre are exactly 1/4. Only certify faces
 * where the reference pull-back is resolved on that first iteration.
 * A near-degenerate turn, ill-scaled origin or nonfinite intermediate returns
 * the entire batch to the reference implementation (including diagnostics). */
int q1_enclosures(int64_t count, const double *vertices, double *padding,
                  double *diameters, double *lower, double *upper,
                  double *axes, double *slab_lo, double *slab_hi) {
    for(int64_t k=0;k<count;k++) {
        const double *x=vertices+12*k;
        double span[3], u[4][3], edge[4][3], n[3], a[3], b[3];
        for(int j=0;j<3;j++) {
            double lo=x[j], hi=x[j];
            for(int i=0;i<4;i++) {
                double z=x[3*i+j];
                if(!isfinite(z))return 0;
                lo=fmin(lo,z); hi=fmax(hi,z);
            }
            lower[3*k+j]=lo; upper[3*k+j]=hi; span[j]=hi-lo;
        }
        double d=diameters[k]=sqrt(dot(span,span));
        if(!(d>1.e-70 && d<1.e70))return 0;
        for(int j=0;j<3;j++) {
            for(int i=0;i<4;i++)u[i][j]=(x[3*i+j]-x[j])/d;
            double mean=.25*(x[j]+x[3+j]+x[6+j]+x[9+j]);
            double center=.25*(u[1][j]+u[2][j]+u[3][j]);
            if(!(fabs((mean-x[j])/d-center)<4.e-12))return 0;
            for(int i=0;i<4;i++)edge[i][j]=u[(i+1)%4][j]-u[i][j];
            a[j]=x[6+j]-x[j]; b[j]=x[9+j]-x[3+j];
        }
        cross(u[1],u[3],n);
        double length=sqrt(dot(n,n));
        /* Keep well clear of the reference 1e-12 thresholds, including
         * loss of accuracy when normalizing almost collinear edges. */
        if(!(length>1.e-5))return 0;
        for(int j=0;j<3;j++)n[j]/=length;
        double lo=0.,hi=0.;
        for(int i=0;i<4;i++) {
            double turn[3]; cross(edge[i],edge[(i+1)%4],turn);
            if(!(dot(turn,n)>1.e-8))return 0;
            double h=dot(u[i],n);
            lo=fmin(lo,h); hi=fmax(hi,h);
        }
        padding[k]=(hi-lo)*d;
        cross(a,b,n);
        length=sqrt(dot(n,n));
        if(!(length>DBL_MIN && isfinite(length)))return 0;
        for(int j=0;j<3;j++)n[j]/=length;
        for(int i=0;i<5;i++) {
            double *axis=axes+15*k+3*i;
            if(i==0) {
                for(int j=0;j<3;j++)axis[j]=n[j];
            } else {
                for(int j=0;j<3;j++)a[j]=x[3*(i%4)+j]-x[3*(i-1)+j];
                cross(a,n,axis);
            }
            length=sqrt(dot(axis,axis));
            if(!(length>DBL_MIN && isfinite(length)))return 0;
            for(int j=0;j<3;j++)axis[j]/=length;
            lo=hi=0.;
            for(int h=1;h<4;h++) {
                for(int j=0;j<3;j++)b[j]=x[3*h+j]-x[j];
                double z=dot(axis,b);
                lo=fmin(lo,z); hi=fmax(hi,z);
            }
            slab_lo[5*k+i]=lo; slab_hi[5*k+i]=hi;
        }
    }
    return 1;
}

static double patch(const double*x,const double*p,double pad,double target,int depth){
 double lo[3],hi[3],a[3],b[3],normal[3],axes[15],offset[3];
 for(int j=0;j<3;j++){lo[j]=hi[j]=x[j];for(int h=1;h<4;h++){lo[j]=fmin(lo[j],x[3*h+j]);hi[j]=fmax(hi[j],x[3*h+j]);}a[j]=x[6+j]-x[j];b[j]=x[9+j]-x[3+j];offset[j]=p[j]-x[j];}
 cross(a,b,normal);double norm=sqrt(dot(normal,normal));if(norm)for(int j=0;j<3;j++)normal[j]/=norm;
 for(int j=0;j<3;j++)axes[j]=normal[j];
 for(int h=0;h<4;h++){for(int j=0;j<3;j++)a[j]=x[3*((h+1)%4)+j]-x[3*h+j];cross(a,normal,axes+3*(h+1));}
 double slab=0;
 for(int h=0;h<5;h++){double *axis=axes+3*h;norm=sqrt(dot(axis,axis));if(norm)for(int j=0;j<3;j++)axis[j]/=norm;
  double low=0,high=0;for(int v=1;v<4;v++){for(int j=0;j<3;j++)a[j]=x[3*v+j]-x[j];double y=dot(a,axis);low=fmin(low,y);high=fmax(high,y);}double y=dot(offset,axis);slab=fmax(slab,fmax(low-y,y-high));}
 double lower=fmax(0,fmax(box(p,lo,hi),slab)-pad);if(lower>=target||depth>=6)return lower;
 double grid[9][3]; /* corners 0..3, midpoints 4..7, center 8 */
 for(int j=0;j<3;j++){grid[8][j]=(x[j]+x[3+j]+x[6+j]+x[9+j])/4.;for(int h=0;h<4;h++){grid[h][j]=x[3*h+j];grid[h+4][j]=(x[3*h+j]+x[3*((h+1)%4)+j])/2.;}}
 const int ids[4][4]={{0,4,8,7},{4,1,5,8},{8,5,2,6},{7,8,6,3}};double best=INFINITY;
 for(int child=0;child<4;child++){double v[12];for(int h=0;h<4;h++)for(int j=0;j<3;j++)v[3*h+j]=grid[ids[child][h]][j];best=fmin(best,patch(v,p,pad,target,depth+1));if(best==0)break;}return best;
}
int distance_bounds(int64_t nq,int64_t nn,int64_t nf,int64_t root,
 const double*points,const double*targets,const double*x,double padding,double scale,
 const double*lo,const double*hi,const int64_t*left,const int64_t*right,const int64_t*facets,
 const double*blo,const double*bhi,const double*axes,const double*slo,const double*shi,
 int64_t*stack,double*pending,int64_t*visited,double*out){
 if(root<0||root>=nn)return -1;for(int64_t f=0;f<nf;f++)visited[f]=-1;
 for(int64_t i=0;i<nq;i++){const double*p=points+3*i;double pad=256*DBL_EPSILON*fmax(scale,fmax(fabs(p[0]),fmax(fabs(p[1]),fabs(p[2]))));
  int64_t top=1;stack[0]=root;pending[0]=0;double best=INFINITY;
  while(top){top--;int64_t node=stack[top];double bound=pending[top];if(bound>=best)continue;if(node<0||node>=nn)return -1;
   if(facets[node]>=0){int64_t f=facets[node]/2;if(f<0||f>=nf)return -1;if(visited[f]==i)continue;visited[f]=i;
    double delta[3];for(int j=0;j<3;j++)delta[j]=p[j]-x[12*f+j];double slab=0;
    for(int h=0;h<5;h++){double y=dot(axes+15*f+3*h,delta);slab=fmax(slab,fmax(slo[5*f+h]-y,y-shi[5*f+h]));}
    double leaf=fmax(0,fmax(box(p,blo+3*f,bhi+3*f),slab)-pad);if(leaf<targets[i])leaf=patch(x+12*f,p,pad,targets[i],0);best=fmin(best,leaf);
   }else{
    int64_t children[2]={left[node],right[node]};double b[2];
    for(int j=0;j<2;j++){if(children[j]<0||children[j]>=nn)return -1;b[j]=fmax(0,box(p,lo+3*children[j],hi+3*children[j])-padding-pad);}
    if(b[0]<b[1]){double t=b[0];b[0]=b[1];b[1]=t;int64_t k=children[0];children[0]=children[1];children[1]=k;}
    for(int j=0;j<2;j++)if(b[j]<best){if(top>=nn)return -1;stack[top]=children[j];pending[top++]=b[j];}
   }
  }
  if(!isfinite(best))return -1;out[i]=best;
 }
 return 0;
}
