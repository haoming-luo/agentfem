/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Stateless nearest point on a closed triangle. The caller still owns the
 * search certificate, competing features, surface orientation and rim policy.
 */
static inline double tri_dot(const double *a, const double *b, int order) {
    const double x=a[0]*b[0], y=a[1]*b[1];
    if(order==2) return fma(a[2],b[2],x)+y;
    if(order==1) return (x+a[2]*b[2])+y;
    return (x+y)+a[2]*b[2];
}

static inline void tri_cross(const double *a, const double *b, double *out) {
    for(int j=0;j<3;++j) {
        const int k=(j+1)%3, l=(j+2)%3;
        out[j]=a[k]*b[l]-a[l]*b[k];
    }
}

static inline void tri_project(const double *x, const double *a, int order, double *q) {
    double ab[3],ac[3],d[3],n[3],c[3];
    for(int j=0;j<3;++j) {
        ab[j]=a[3+j]-a[j]; ac[j]=a[6+j]-a[j]; d[j]=x[j]-a[j];
    }
    tri_cross(ab,ac,n);
    double den=tri_dot(n,n,order);
    if(!(den>0.)) den=1.;
    tri_cross(d,ac,c);
    double v=tri_dot(c,n,order)/den;
    tri_cross(ab,d,c);
    double w=tri_dot(c,n,order)/den;
    q[3]=1.-v-w; q[4]=v; q[5]=w;
    for(int j=0;j<3;++j) {
        q[j]=(a[j]+v*ab[j])+w*ac[j];
        d[j]=x[j]-q[j];
    }
    q[6]=tri_dot(d,d,order);
    if(q[3]>=0. && v>=0. && w>=0.) return;
    double best=INFINITY;
    for(int i=0;i<3;++i) {
        int k=(i+1)%3;
        const double *u=a+3*i;
        for(int j=0;j<3;++j) {
            ab[j]=a[3*k+j]-u[j]; d[j]=x[j]-u[j];
        }
        double t=tri_dot(d,ab,order)/tri_dot(ab,ab,order);
        t=t<0. ? 0. : (t>1. ? 1. : t);
        for(int j=0;j<3;++j) {
            c[j]=u[j]+t*ab[j]; d[j]=x[j]-c[j];
        }
        double dist=tri_dot(d,d,order);
        if(dist<best) {
            q[3]=q[4]=q[5]=0.;
            q[3+i]=1.-t; q[3+k]=t;
            memcpy(q,c,sizeof(c));
            q[6]=best=dist;
        }
    }
}

static PyObject *triangle_pairs(PyObject *self, PyObject *args) {
    PyObject *obj[4], *out=NULL;
    Py_buffer b[4]={{0}};
    int order, acquired=0;
    if(!PyArg_ParseTuple(args,"OOOOi",&obj[0],&obj[1],&obj[2],&obj[3],&order)) return NULL;
    for(;acquired<4;++acquired)
        if(PyObject_GetBuffer(obj[acquired],b+acquired,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT)<0) goto done;
    for(int i=0;i<4;++i) {
        const char *fmt=b[i].format;
        if(b[i].itemsize!=8 || !fmt || b[i].len%8 || (uintptr_t)b[i].buf%8 ||
           (i<2 ? strcmp(fmt,"d") : (strcmp(fmt,"l") && strcmp(fmt,"q")))) {
            PyErr_SetString(PyExc_ValueError,"Expected aligned double coordinates and int64 indices.");
            goto done;
        }
    }
    const Py_ssize_t count=b[2].len/8;
    if(b[0].len%24 || b[1].len%72 || b[2].len!=b[3].len ||
       count>PY_SSIZE_T_MAX/56 || order<0 || order>2) {
        PyErr_SetString(PyExc_ValueError,"Invalid triangle projection buffers."); goto done;
    }
    out=PyBytes_FromStringAndSize(NULL,count*56);
    if(!out) goto done;
    char *dst=PyBytes_AS_STRING(out);
    const double *points=b[0].buf, *faces=b[1].buf;
    int invalid=0;
    Py_BEGIN_ALLOW_THREADS
    for(Py_ssize_t i=0;i<count;++i) {
        int64_t row,facet;
        memcpy(&row,(const char *)b[2].buf+8*i,8);
        memcpy(&facet,(const char *)b[3].buf+8*i,8);
        if(row<0 || row>=b[0].len/24 || facet<0 || facet>=b[1].len/72) {
            invalid=1; break;
        }
        double q[7];
        tri_project(points+row*3,faces+facet*9,order,q);
        memcpy(dst+56*i,q,56);
    }
    Py_END_ALLOW_THREADS
    if(invalid) {
        Py_CLEAR(out);
        PyErr_SetString(PyExc_IndexError,"Invalid point or facet in triangle projection.");
    }
done:
    while(acquired) PyBuffer_Release(b+--acquired);
    return out;
}

/* Traverse one complete point at a time. Return a prefix if the next row
 * would exhaust the pair budget. Never truncate one point's search. */
static PyObject *triangle_boxes(PyObject *self, PyObject *args) {
    PyObject *obj[6], *out=NULL, *result=NULL;
    Py_buffer b[6]={{0}};
    int order, acquired=0;
    Py_ssize_t root;
    double radius;
    if(!PyArg_ParseTuple(args,"OOOOOOndi",&obj[0],&obj[1],&obj[2],&obj[3],&obj[4],
                         &obj[5],&root,&radius,&order)) return NULL;
    for(;acquired<6;++acquired)
        if(PyObject_GetBuffer(obj[acquired],b+acquired,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT)<0) goto done;
    for(int i=0;i<6;++i) {
        const char *fmt=b[i].format;
        if(b[i].itemsize!=8 || !fmt || b[i].len%8 || (uintptr_t)b[i].buf%8 ||
           (i<=4 ? strcmp(fmt,"d") : (strcmp(fmt,"l") && strcmp(fmt,"q")))) {
            PyErr_SetString(PyExc_ValueError,"Expected double coordinates and int64 BVH nodes.");
            goto done;
        }
    }
    const Py_ssize_t count=b[0].len/24, nodes=b[3].len/24, cap=65536;
    if(b[0].len%24 || b[1].len!=b[0].len || b[2].len!=count*8 ||
       b[3].len%24 || b[4].len!=b[3].len || b[5].len!=b[3].len ||
       order<0 || order>2 || !(radius>=0.)) {
        PyErr_SetString(PyExc_ValueError,"Invalid BVH buffers."); goto done;
    }
    out=PyBytes_FromStringAndSize(NULL,8*cap*3);
    if(!out) goto done;
    char *dst=PyBytes_AS_STRING(out);
    memset(dst,0,8*cap*3);
    const double *x=b[0].buf, *ref=b[1].buf, *limit=b[2].buf, *lo=b[3].buf,*hi=b[4].buf;
    Py_ssize_t rows=0, pairs=0;
    int stop=0;
    Py_BEGIN_ALLOW_THREADS
    for(; rows<count && rows<cap; ++rows) {
        int64_t stack[96]={root}, visited=0;
        int depth=1;
        Py_ssize_t checked=0, start=pairs;
        while(depth) {
            int64_t node=stack[--depth];
            if(node<0 || node>=nodes || ++checked>nodes) {stop=-1; break;}
            double d[3],e[3];
            for(int j=0;j<3;++j) {
                const double a=x[3*rows+j], l=lo[3*node+j], h=hi[3*node+j];
                const double box=a<l ? l : (a>h ? h : a);
                d[j]=box-a; e[j]=box-ref[3*rows+j];
            }
            double bound=limit[rows];
            if(radius>0.) bound+=radius*(2.*sqrt(tri_dot(e,e,order))+radius);
            if(tri_dot(d,d,order)>bound) continue;
            ++visited;
            int64_t index[3];
            memcpy(index,(const char *)b[5].buf+24*node,24);
            if(index[2]>=0) {
                if(pairs==cap) {stop=1; break;}
                int64_t row=rows;
                memcpy(dst+8*pairs,&row,8);
                memcpy(dst+8*(cap+pairs),index+2,8);
                ++pairs;
            } else {
                if(depth>94) {stop=1; break;}
                stack[depth++]=index[1]; stack[depth++]=index[0];
            }
        }
        if(stop || pairs==start) {pairs=start; break;}
        memcpy(dst+8*(2*cap+rows),&visited,8);
    }
    Py_END_ALLOW_THREADS
    if(stop<0) PyErr_SetString(PyExc_ValueError,"Invalid triangle tree.");
    else result=Py_BuildValue("nnO",rows,pairs,out);
    Py_DECREF(out);
done:
    while(acquired) PyBuffer_Release(b+--acquired);
    return result;
}
