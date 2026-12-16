/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Generic Q1 arithmetic; uncertain predicates retain the reference fallback.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>
extern int64_t box_search(int64_t,int64_t,const double*,const double*,const int64_t*,const int64_t*,const int64_t*,const double*,const double*,int64_t*,int64_t*);
extern int convex_q1(const double*,const double*,double*);
static int compare(const void*a,const void*b){int64_t x=*(const int64_t*)a,y=*(const int64_t*)b;return (x>y)-(x<y);}
int batch_boxes(int64_t nq,int64_t nn,int64_t root,int64_t capacity,
 const double*points,double radius,const double*lo,const double*hi,
 const int64_t*left,const int64_t*right,const int64_t*facets,
 int64_t*stack,int64_t*scratch,int64_t*counts,int64_t*out){
 for(int64_t i=0;i<nq;i++){
  double lower[3],upper[3];for(int j=0;j<3;j++){lower[j]=points[3*i+j]-radius;upper[j]=points[3*i+j]+radius;}
  int64_t n=box_search(nn,root,lo,hi,left,right,facets,lower,upper,stack,scratch);if(n<0)return -1;
  for(int64_t k=0;k<n;k++)scratch[k]/=2;qsort(scratch,n,sizeof(int64_t),compare);
  int64_t count=0;
  for(int64_t k=0;k<n;k++)if(k==0||scratch[k]!=scratch[k-1]){if(count>=capacity)return -2;out[i*capacity+count++]=scratch[k];}
  counts[i]=count;
 }
 return 0;
}
/* A Q1 patch is a convex combination of its four corners. The largest
 * coordinate gap to that box is a lower bound on Euclidean distance.
 * Keep a conservative rounding margin even for translated small patches. */
static double box_gap(const double *x, const double *p) {
    double gap=0., magnitude=0.;
    for(int k=0;k<3;k++) {
        double lo=fmin(fmin(x[k],x[k+3]),fmin(x[k+6],x[k+9]));
        double hi=fmax(fmax(x[k],x[k+3]),fmax(x[k+6],x[k+9]));
        magnitude=fmax(magnitude,fmax(fabs(p[k]),fmax(fabs(lo),fabs(hi))));
        gap=fmax(gap,fmax(lo-p[k],p[k]-hi));
    }
    return gap-1024.*DBL_EPSILON*magnitude;
}

/* For any nonzero direction n, min_i n.(p-x_i)/|n| bounds distance
 * from below: Q1 weights are nonnegative and sum to one. A vector from
 * an edge to p is just a suggested direction; even an inaccurate edge
 * parameter is safe because we test ALL vertices, including warped ones.
 * Rescale n before the test. Leave roundoff and close races unresolved. */
static int beyond_support(const double *x,const double *p,double cutoff) {
    double r[4][3], magnitude=cutoff;
    for(int k=0;k<3;k++) {
        magnitude=fmax(magnitude,fabs(p[k]));
        for(int i=0;i<4;i++) {
            magnitude=fmax(magnitude,fabs(x[3*i+k]));
            r[i][k]=p[k]-x[3*i+k];
        }
    }
    if(!(magnitude>=DBL_MIN/DBL_EPSILON && magnitude<DBL_MAX/16.))return 0;
    double safe=cutoff+1024.*DBL_EPSILON*magnitude;
    for(int i=0;i<4;i++) {
        double edge[3],n[3],len=0.,t=0.,scale=0.;
        for(int k=0;k<3;k++) {
            edge[k]=r[i][k]-r[(i+1)%4][k];
            len+=edge[k]*edge[k];
            t+=edge[k]*r[i][k];
        }
        if(!(len>0.) || !isfinite(len) || !isfinite(t))continue;
        t=fmin(1.,fmax(0.,t/len));
        for(int k=0;k<3;k++) {
            n[k]=r[i][k]-t*edge[k];
            scale=fmax(scale,fabs(n[k]));
        }
        if(!(scale>=DBL_MIN))continue;
        for(int k=0;k<3;k++)n[k]/=scale;
        double threshold=safe*sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
        int j=0;
        for(;j<4;j++)
            if(!(n[0]*r[j][0]+n[1]*r[j][1]+n[2]*r[j][2]>threshold))break;
        if(j==4)return 1;
    }
    return 0;
}

/* Disjoint query rows, shared immutable vertices. Never rank an
 * uncertified projection. Preserve all answers on the exact fallback. */
void project_rows(int64_t n,const double *points,const int64_t *ids,
                  const int64_t *counts,const int64_t *starts,int64_t *winner,
                  int64_t capacity,int64_t nf,const double *x,const double *scales,
                  double radius,int64_t *status,double *out) {
    for(int64_t i=0;i<n;i++) {
        double best=INFINITY, second=INFINITY, scale=radius;
        int64_t first=-1, nearest=0;
        int complete=1;
        double lower[64];
        int prune=counts[i]>1 && counts[i]<=64;
        if(prune) {
            for(int64_t j=0;j<counts[i];j++) {
                int64_t face=ids[i*capacity+j];
                if(face<0 || face>=nf) { prune=0; break; }
                scale=fmax(scale,scales[face]);
                lower[j]=box_gap(x+12*face,points+3*i);
                if(lower[j]<lower[nearest]) nearest=j;
            }
        }
        if(!prune) nearest=0;
        for(int64_t slot=0;slot<counts[i];slot++) {
            int64_t j=(slot==0 ? nearest : slot==nearest ? 0 : slot);
            int64_t face=ids[i*capacity+j], k=starts[i]+j;
            if(face<0 || face>=nf) { status[k]=0; complete=0; continue; }
            if(prune && ((best<=radius && lower[j]-best>256.*DBL_EPSILON*scale)
                    || beyond_support(x+12*face,points+3*i,
                                      fmin(best,radius)+256.*DBL_EPSILON*scale))) {
                status[k]=-1;
                continue;
            }
            status[k]=convex_q1(x+12*face,points+3*i,out+13*k);
            if(!status[k]) { complete=0; continue; }
            double d=out[13*k+12];
            if(!isfinite(d) || !isfinite(scales[face])) { complete=0; continue; }
            scale=fmax(scale,scales[face]);
            if(d<best) { second=best; best=d; first=j; }
            else if(d<second) second=d;
        }
        winner[i]=(complete && best<=radius && second-best>128.*DBL_EPSILON*scale)
                     ? first : -1;
        if(winner[i]<0 && prune) {
            for(int64_t j=0;j<counts[i];j++) {
                int64_t k=starts[i]+j;
                if(status[k]<0)
                    status[k]=convex_q1(x+12*ids[i*capacity+j],points+3*i,out+13*k);
            }
        }
    }
}

/* One result per certified query. Keep all candidates for unresolved rows
 * in a separate, lane-local span after the n winners. An overflow requests
 * the original two-pass search. Never truncate the candidate list. */
int compact_search_lane(int64_t first, int64_t stride, int64_t n, int64_t nn,
        int64_t root, int64_t capacity, const double *points, double box_radius,
        const double *lo, const double *hi, const int64_t *left,
        const int64_t *right, const int64_t *facets, int64_t *stack,
        int64_t *scratch, int64_t *counts, int64_t *ids,
        int64_t limit, int64_t *starts, int64_t *winner,
        int64_t nf, const double *x, const double *scales, double radius,
        int64_t *status, double *out) {
    if(capacity<1 || capacity>64 || first<0 || first>=stride || limit<0)return -1;
    int64_t cursor=n+first*limit, end=cursor+limit;
    int64_t row[64], flags[64], zero=0, slot;
    double projected[64*13];
    for(int64_t i=first;i<n;i+=stride) {
        if(batch_boxes(1,nn,root,capacity,points+3*i,box_radius,lo,hi,
                       left,right,facets,stack,scratch,counts+i,row))return -1;
        project_rows(1,points+3*i,row,counts+i,&zero,&slot,
                     capacity,nf,x,scales,radius,flags,projected);
        if(slot>=0) {
            winner[i]=row[slot];
            memcpy(out+13*i,projected+13*slot,13*sizeof(double));
            continue;
        }
        if(counts[i]>end-cursor)return 1;
        winner[i]=-1;
        starts[i]=cursor;
        for(int64_t j=0;j<counts[i];j++,cursor++) {
            ids[cursor]=row[j];
            status[cursor]=flags[j];
            if(flags[j])memcpy(out+13*cursor,projected+13*j,13*sizeof(double));
        }
    }
    return 0;
}
