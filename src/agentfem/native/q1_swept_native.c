/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Generic Q1 arithmetic; uncertain predicates retain the reference fallback.
 */
#include <math.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>

/* A moving Q1 patch relative to a linearly moving point lies inside
 * the convex hull of its eight endpoint controls. Any direction suffices:
 * the rounded diagonal cross product is just a candidate, not a normal
 * whose accuracy is assumed. Test the eight signs before interval work.
 * A component contributes a subtraction and multiplication plus at most
 * two additions. The bound covers those four roundings, the magnitude
 * sum and underflow. Fall through on near-cancellation or overflow. */
static double plane_clearance(const double *a, const double *b,
                              const double *p, const double *q) {
    double v[3], w[3], n[3];
    for (int j=0;j<3;j++) {
        v[j]=a[j+6]-a[j];
        w[j]=a[j+9]-a[j+3];
    }
    double scale=0.;
    for (int j=0;j<3;j++) {
        int r=(j+1)%3, s=(j+2)%3;
        n[j]=v[r]*w[s]-v[s]*w[r];
        scale=fmax(scale,fabs(n[j]));
    }
    if (!(scale>0.) || !isfinite(scale)) return 0;
    for (int j=0;j<3;j++) n[j]/=scale;
    int positive=1, negative=1;
    double margin=DBL_MAX;
    for (int t=0;t<2;t++) {
        const double *u=t?b:a, *point=t?q:p;
        for (int k=0;k<4;k++,u+=3) {
            double x=(u[0]-point[0])*n[0], y=(u[1]-point[1])*n[1],
                   z=(u[2]-point[2])*n[2];
            double dot=(x+y)+z;
            double pad=32.*DBL_EPSILON*(fabs(x)+fabs(y)+fabs(z))+32.*DBL_MIN;
            positive &= dot>pad;
            negative &= dot< -pad;
            if (!(positive|negative)) return 0;
            margin=fmin(margin,fabs(dot)-pad);
        }
    }
    /* ||n|| <= sqrt(3). Halving the guarded support distance rounds down
     * conservatively, including when the old face is warped. */
    return .5*margin;
}

/* Sufficient separation proof only. Every dot-product operation is enclosed
 * with outward rounding; unresolved control hulls go to rational subdivision. */
static int filtered(const double *a,const double*b,const double*p,const double*q){
 double d[8][3],lo[8][3],hi[8][3];const int map[4]={0,3,1,2};
 for(int t=0;t<2;t++)for(int k=0;k<4;k++)for(int j=0;j<3;j++){
  int i=4*t+k;d[i][j]=(t?b:a)[3*map[k]+j]-(t?q:p)[j];
  lo[i][j]=nextafter(d[i][j],-INFINITY);hi[i][j]=nextafter(d[i][j],INFINITY);
  if(!isfinite(lo[i][j])||!isfinite(hi[i][j]))return 0;
 }
 for(int j=0;j<3;j++){
  int positive=1,negative=1;
  for(int i=0;i<8;i++){positive=positive&&(lo[i][j]>0);negative=negative&&(hi[i][j]<0);}
  if(positive||negative)return 1;
 }
 for(int dim=0;dim<3;dim++)for(int side=0;side<2;side++){
  int face[4],h=0;
  for(int i=0;i<8;i++)if(((i>>(2-dim))&1)==side)face[h++]=i;
  double v[3],w[3],axis[3],scale=0;
  for(int j=0;j<3;j++){v[j]=d[face[3]][j]-d[face[0]][j];w[j]=d[face[1]][j]-d[face[2]][j];}
  for(int j=0;j<3;j++){
   axis[j]=v[(j+1)%3]*w[(j+2)%3]-v[(j+2)%3]*w[(j+1)%3];
   scale=fmax(scale,fabs(axis[j]));
  }
  if(!isfinite(scale)||scale==0)continue;
  for(int j=0;j<3;j++)axis[j]/=scale;
  int positive=1,negative=1;
  for(int i=0;i<8;i++){
   double lower=0,upper=0;
   for(int j=0;j<3;j++){
    double x=lo[i][j]*axis[j],y=hi[i][j]*axis[j];
    if(!isfinite(x)||!isfinite(y)){positive=negative=0;break;}
    double l=nextafter(fmin(x,y),-INFINITY),u=nextafter(fmax(x,y),INFINITY);
    if(j==0){lower=l;upper=u;}
    else {lower=nextafter(lower+l,-INFINITY);upper=nextafter(upper+u,INFINITY);}
   }
   positive=positive&&(lower>0);negative=negative&&(upper<0);
   if(!positive&&!negative)break;
  }
  if(positive||negative)return 1;
 }
 return 0;
}

#ifdef Q1_INTERVAL_SUBDIVISION
#ifndef Q1_REFINE_DEPTH
#define Q1_REFINE_DEPTH 6
#endif
#ifndef Q1_REFINE_BOXES
#define Q1_REFINE_BOXES 127
#endif
static int control_separated(double lo[8][3],double hi[8][3]){
 for(int j=0;j<3;j++){int pos=1,neg=1;
  for(int i=0;i<8;i++){pos=pos&&(lo[i][j]>0);neg=neg&&(hi[i][j]<0);}
  if(pos||neg)return 1;
 }
 double center[8][3];
 for(int i=0;i<8;i++)for(int j=0;j<3;j++)center[i][j]=lo[i][j]+.5*(hi[i][j]-lo[i][j]);
 for(int dim=0;dim<3;dim++)for(int side=0;side<2;side++){
  int face[4],h=0;for(int i=0;i<8;i++)if(((i>>(2-dim))&1)==side)face[h++]=i;
  double v[3],w[3],axis[3],scale=0;
  for(int j=0;j<3;j++){v[j]=center[face[3]][j]-center[face[0]][j];w[j]=center[face[1]][j]-center[face[2]][j];}
  for(int j=0;j<3;j++){axis[j]=v[(j+1)%3]*w[(j+2)%3]-v[(j+2)%3]*w[(j+1)%3];scale=fmax(scale,fabs(axis[j]));}
  if(!isfinite(scale)||scale==0)continue;
  for(int j=0;j<3;j++)axis[j]/=scale;
  int pos=1,neg=1;
  for(int i=0;i<8;i++){
   double l=0,u=0;
   for(int j=0;j<3;j++){
    double x=lo[i][j]*axis[j],y=hi[i][j]*axis[j];
    if(!isfinite(x)||!isfinite(y)){pos=neg=0;break;}
    double a=nextafter(fmin(x,y),-INFINITY),b=nextafter(fmax(x,y),INFINITY);
    if(j==0){l=a;u=b;}else{l=nextafter(l+a,-INFINITY);u=nextafter(u+b,INFINITY);}
   }
   pos=pos&&(l>0);neg=neg&&(u<0);if(!pos&&!neg)break;
  }
  if(pos||neg)return 1;
 }
 return 0;
}
static int refine(double lo[8][3],double hi[8][3],int depth,int *visited){
 if(++*visited>Q1_REFINE_BOXES)return 0;
 if(control_separated(lo,hi))return 1;
 if(depth==Q1_REFINE_DEPTH)return 0;
 int axis=0;double largest=-1;
 for(int d=0;d<3;d++){int bit=1<<(2-d);double span=0;
  for(int i=0;i<8;i++)if(!(i&bit))for(int j=0;j<3;j++)
   span=fmax(span,fabs((lo[i|bit][j]-lo[i][j])+(hi[i|bit][j]-hi[i][j])));
  if(span>largest){largest=span;axis=d;}
 }
 if(!isfinite(largest)||largest<=0)return 0;
 int bit=1<<(2-axis);double ll[8][3],lh[8][3],rl[8][3],rh[8][3];
 for(int i=0;i<8;i++)if(!(i&bit))for(int j=0;j<3;j++){
  int k=i|bit;
  double ml=nextafter(nextafter(lo[i][j]+lo[k][j],-INFINITY)*.5,-INFINITY);
  double mh=nextafter(nextafter(hi[i][j]+hi[k][j],INFINITY)*.5,INFINITY);
  if(!isfinite(ml)||!isfinite(mh))return 0;
  ll[i][j]=lo[i][j];lh[i][j]=hi[i][j];ll[k][j]=ml;lh[k][j]=mh;
  rl[i][j]=ml;rh[i][j]=mh;rl[k][j]=lo[k][j];rh[k][j]=hi[k][j];
 }
 return refine(ll,lh,depth+1,visited)&&refine(rl,rh,depth+1,visited);
}
static int refined_filter(const double*a,const double*b,const double*p,const double*q){
 double lo[8][3],hi[8][3];const int map[4]={0,3,1,2};int visited=0;
 for(int t=0;t<2;t++)for(int k=0;k<4;k++)for(int j=0;j<3;j++){
  double v=(t?b:a)[3*map[k]+j]-(t?q:p)[j];
  lo[4*t+k][j]=nextafter(v,-INFINITY);hi[4*t+k][j]=nextafter(v,INFINITY);
  if(!isfinite(lo[4*t+k][j])||!isfinite(hi[4*t+k][j]))return 0;
 }
 return refine(lo,hi,0,&visited);
}
#endif

/* A Q1 point moves by a convex combination of the four corner motions.
 * Bound its motion RELATIVE to the query, not to a remote part of the solid.
 * Only a certified old exterior clearance permits this shortcut. */
static double local_clearance(const double *p,const double *q,const double *a,
                              const double *b,double gap,double pad){
 double radius2=0.;
 for(int k=0;k<4;k++){
  double d2=0.;
  for(int j=0;j<3;j++){
   double d=(q[3*k+j]-b[j])-(p[3*k+j]-a[j]);
   d2+=d*d;
  }
  if(!isfinite(d2))return 0.;
  radius2=fmax(radius2,d2);
 }
 double lower=gap-sqrt(radius2)-pad;
 if(lower>pad)return lower;
 return plane_clearance(p,q,a,b)-pad;
}

static int64_t swept_impl(const int64_t*cells,int64_t nq,int64_t nn,int64_t capacity,
 const int64_t*left,const int64_t*right,const int64_t*facet,
 const double*x0,const double*x1,const double*p0,const double*p1,
 double*lo,double*hi,int64_t*stack,int64_t*out,const double*gaps,double*clearance,int refit){
 if(refit)for(int64_t i=nn-1;i>=0;i--){
  int64_t f=facet[i];
  for(int j=0;j<3;j++){
   if(f>=0){double l=INFINITY,u=-INFINITY;
    for(int k=0;k<4;k++){
     int64_t id=cells?cells[4*f+k]:4*f+k;
     double a=x0[3*id+j],b=x1[3*id+j];
     l=fmin(l,fmin(a,b));u=fmax(u,fmax(a,b));
    }
    lo[3*i+j]=l;hi[3*i+j]=u;
   }else{lo[3*i+j]=fmin(lo[3*left[i]+j],lo[3*right[i]+j]);hi[3*i+j]=fmax(hi[3*left[i]+j],hi[3*right[i]+j]);}
  }
 }
 int64_t count=0;
 for(int64_t i=0;i<nq;i++){
  const double*a=p0+3*i,*b=p1+3*i;double l[3],u[3];
  for(int j=0;j<3;j++){l[j]=fmin(a[j],b[j]);u[j]=fmax(a[j],b[j]);}
  double bound=0.,pad=0.;
  if(gaps){
   double scale=gaps[i];
   for(int j=0;j<3;j++){
    scale=fmax(scale,fmax(fabs(lo[j]),fabs(hi[j])));
    scale=fmax(scale,fmax(fabs(l[j]),fabs(u[j])));
   }
   /* Also cover a loss of the three squared components in radius2
    * to subnormal rounding or flush-to-zero. */
   pad=2048.*DBL_EPSILON*scale+4.*sqrt(DBL_MIN);
   bound=DBL_MAX;
   clearance[i]=0.;
   if(!(gaps[i]>pad) || scale>DBL_MAX/16.)continue;
  }
  int64_t top=0;stack[top++]=0;
  while(top){int64_t node=stack[--top];int overlap=1;
   if(!gaps){
    for(int j=0;j<3;j++)if(lo[3*node+j]>u[j]||hi[3*node+j]<l[j]){overlap=0;break;}
   }else{
    /* Keep the strongest axis to avoid repeatedly exhausting an otherwise
     * wide clearance on a grazing edge of a remote subtree. */
    double distance=0.;
    for(int j=0;j<3;j++)
     distance=fmax(distance,fmax(lo[3*node+j]-u[j],l[j]-hi[3*node+j]));
    if(distance>pad){
     bound=fmin(bound,distance-pad);
     overlap=0;
    }
   }
   if(!overlap)continue;
   int64_t f=facet[node];
   if(f<0){stack[top++]=left[node];stack[top++]=right[node];}
   else {
    double old[12],current[12];
    const double *p,*q;
    if(cells) {
     for(int k=0;k<4;k++)for(int j=0;j<3;j++){
      int64_t id=3*cells[4*f+k]+j;
      old[3*k+j]=x0[id];current[3*k+j]=x1[id];
     }
     p=old;q=current;
    }else {p=x0+12*f;q=x1+12*f;}
    if(gaps){
     bound=fmin(bound,local_clearance(p,q,a,b,gaps[i],pad));
     if(!(bound>pad))break;
     continue;
    }
    if(plane_clearance(p,q,a,b)>0 || filtered(p,q,a,b))continue;
#ifdef Q1_INTERVAL_SUBDIVISION
    if(refined_filter(p,q,a,b))continue;
#endif
    if(count==capacity)return -1;
    out[2*count]=i;out[2*count+1]=f;count++;
   }
  }
  if(gaps && bound>pad)clearance[i]=bound;
 }
 return count;
}

/* Keep the packed ABI for existing callers. Indexed meshes only gather a
 * facet's vertices if a query box actually overlaps it. */
int64_t swept_candidates(int64_t nq,int64_t nn,int64_t capacity,
 const int64_t*left,const int64_t*right,const int64_t*facet,
 const double*x0,const double*x1,const double*p0,const double*p1,
 double*lo,double*hi,int64_t*stack,int64_t*out){
 return swept_impl(NULL,nq,nn,capacity,left,right,facet,x0,x1,p0,p1,lo,hi,stack,out,NULL,NULL,1);
}

static int valid_cells(int64_t vertex_count,const int64_t *cells,int64_t nn){
 if(!cells || vertex_count<=0 || nn<=0 || nn%2==0)return 0;
 for(int64_t i=0;i<4*(nn/2+1);i++)
  if(cells[i]<0 || cells[i]>=vertex_count)return 0;
 return 1;
}

int64_t swept_indexed_candidates(int64_t vertex_count,const int64_t*cells,
 int64_t nq,int64_t nn,int64_t capacity,
 const int64_t*left,const int64_t*right,const int64_t*facet,
 const double*x0,const double*x1,const double*p0,const double*p1,
 double*lo,double*hi,int64_t*stack,int64_t*out){
 if(!valid_cells(vertex_count,cells,nn))return -1;
 return swept_impl(cells,nq,nn,capacity,left,right,facet,x0,x1,p0,p1,lo,hi,stack,out,NULL,NULL,1);
}

/* The caller owns the boxes produced by swept_exterior_clearance.
 * The same endpoint coordinates and ordered topology are mandatory.
 * Always traverse anew for the supplied queries. */
int64_t swept_prepared_candidates(int64_t vertex_count,const int64_t*cells,
 int64_t nq,int64_t nn,int64_t capacity,
 const int64_t*left,const int64_t*right,const int64_t*facet,
 const double*x0,const double*x1,const double*p0,const double*p1,
 double*lo,double*hi,int64_t*stack,int64_t*out){
 if(!valid_cells(vertex_count,cells,nn))return -1;
 return swept_impl(cells,nq,nn,capacity,left,right,facet,x0,x1,p0,p1,lo,hi,stack,out,NULL,NULL,0);
}

int64_t swept_exterior_clearance(int64_t vertex_count,const int64_t*cells,
 int64_t nq,int64_t nn,const int64_t*left,const int64_t*right,const int64_t*facet,
 const double*x0,const double*x1,const double*p0,const double*p1,
 double*lo,double*hi,int64_t*stack,const double*gaps,double*clearance){
 if(!valid_cells(vertex_count,cells,nn))return -1;
 return swept_impl(cells,nq,nn,0,left,right,facet,x0,x1,p0,p1,lo,hi,stack,NULL,gaps,clearance,1);
}
