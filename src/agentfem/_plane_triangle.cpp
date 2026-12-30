// SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
// SPDX-License-Identifier: Apache-2.0
// Fused, serial P1 arithmetic. No boundary conditions, stepping or state ownership.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error Plane stress needs strict finite arithmetic.
#endif
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double)==8);

// Frozen end-point rate integration. F and dF have two rows; S uses tensor shear.
// The default is the plane-stress Schur complement; mixed shear is opt-in only.
static bool jaumann(double p, double q, double r, double s,
                    double dp, double dq, double dr, double ds,
                    double mu, double nu, bool mixed,
                    const double* prev, double* next) {
    const double A=p*p+r*r, B=q*q+s*s, H=p*q+r*s, det=A*B-H*H;
    if (!(p*s-q*r>0 && (p-dp)*(s-ds)-(q-dq)*(r-dr)>0 &&
          det>0 && std::isfinite(det) && 1+2*prev[3]>0)) return false;
    const double x=B/det, y=A/det, z=-H/det, w=1/(1+2*prev[3]);
    const double i=p*dp+r*dr, j=q*dq+s*ds, h=.5*(p*dq+q*dp+r*ds+s*dr);
    // Use the analytically condensed Lamé modulus in standard mode, including
    // near incompressibility. Keep the explicit old elimination in mixed mode.
    const double l=2*mu*nu/(mixed ? 1-2*nu : 1-nu), a=2*mu+l;
    double e11=a*x*x, e22=a*y*y, e12=2*mu*z*z+l*x*y;
    double e14=a*x*z, e24=a*y*z, e44=(mu+l)*z*z+mu*x*y;
    if (mixed) {
        const double c13=l*x*w, c23=l*y*w, c43=l*z*w, c33=a*w*w;
        e11-=c13*c13/c33; e22-=c23*c23/c33; e12-=c13*c23/c33;
        e14-=c13*c43/c33; e24-=c23*c43/c33;
        e44-=c43*e44/c33;
        next[3]=prev[3]-(c13*i+2*c43*h+c23*j)/c33;
    } else {
        next[3]=prev[3]-(nu/(1-nu))*(x*i+2*z*h+y*j)/w;
    }
    const double X=prev[0], Y=prev[1], Z=prev[2];
    next[0]=X+(e11*i+e12*j+2*e14*h-2*(x*X*i+z*Z*j+(x*Z+z*X)*h));
    next[1]=Y+(e12*i+e22*j+2*e24*h-2*(z*Z*i+y*Y*j+(y*Z+z*Y)*h));
    next[2]=Z+(e14*i+e24*j+2*e44*h-(x*Z+z*X)*i-(z*Y+y*Z)*j-(x*Y+2*z*Z+y*X)*h);
    return 1+2*next[3]>0 && std::isfinite(next[3]) && std::isfinite(next[0])
        && std::isfinite(next[1]) && std::isfinite(next[2]);
}

struct Buffer {
    Py_buffer b{};
    ~Buffer() { if (b.obj) PyBuffer_Release(&b); }
    bool read(PyObject* obj, int cols, bool write=false, bool index=false) {
        const int flags=PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (write ? PyBUF_WRITABLE : 0);
        if (PyObject_GetBuffer(obj,&b,flags)<0) return false;
        const auto width=index ? sizeof(int32_t) : sizeof(double);
        if (!b.format || std::strcmp(b.format,index ? "i" : "d") ||
            b.itemsize!=static_cast<Py_ssize_t>(width) || reinterpret_cast<uintptr_t>(b.buf)%width ||
            b.ndim!=(cols==1 ? 1 : 2) || (cols>1 && b.shape[1]!=cols) ||
            b.len<=0 || b.len%(cols*b.itemsize) || b.shape[0]!=b.len/(cols*b.itemsize)) {
            PyErr_SetString(PyExc_ValueError,"Expected aligned C-order triangle buffers with matching shapes");
            return false;
        }
        return true;
    }
    bool intersects(const Buffer& other) const {
        auto x=reinterpret_cast<uintptr_t>(b.buf), y=reinterpret_cast<uintptr_t>(other.b.buf);
        return x<=y ? y-x<static_cast<uintptr_t>(b.len) : x-y<static_cast<uintptr_t>(other.b.len);
    }
};

static PyObject* assemble(PyObject*, PyObject* args) {
    PyObject* obj[7];
    double mu,nu;
    int mixed;
    if (!PyArg_ParseTuple(args,"OOOOOOOddp",&obj[0],&obj[1],&obj[2],&obj[3],
                          &obj[4],&obj[5],&obj[6],&mu,&nu,&mixed)) return nullptr;
    Buffer v[7];
    const int cols[]={3,7,1,1,4,4,1};
    for (int k=0;k<7;++k) {
        if (!v[k].read(obj[k],cols[k],k>=5,k==0)) return nullptr;
        if (k>=5) for (int j=0;j<k;++j) if (v[k].intersects(v[j])) {
            PyErr_SetString(PyExc_ValueError,"Triangle outputs must be disjoint");
            return nullptr;
        }
    }
    const auto n=v[0].b.shape[0], size=v[2].b.shape[0];
    if (v[1].b.shape[0]!=n || v[4].b.shape[0]!=n || v[5].b.shape[0]!=n ||
        v[3].b.shape[0]!=size || v[6].b.shape[0]!=size || size%2 ||
        !(mu>0 && std::isfinite(mu) && nu>-1 && nu<.5)) {
        PyErr_SetString(PyExc_ValueError,"Triangle material or array sizes do not match");
        return nullptr;
    }
    auto blocks=static_cast<const int32_t*>(v[0].b.buf);
    auto grad=static_cast<const double*>(v[1].b.buf);
    auto u=static_cast<const double*>(v[2].b.buf);
    auto trial=static_cast<const double*>(v[3].b.buf);
    auto state=static_cast<const double*>(v[4].b.buf);
    auto next=static_cast<double*>(v[5].b.buf);
    auto force=static_cast<double*>(v[6].b.buf);
    std::memset(force,0,v[6].b.len);
    for (Py_ssize_t k=0;k<n;++k,blocks+=3,grad+=7,state+=4,next+=4) {
        double p=0,q=0,r=0,s=0,dp=0,dq=0,dr=0,ds=0;
        for (int j=0;j<3;++j) {
            const Py_ssize_t node=blocks[j];
            if (node<0 || node>=size/2) {
                PyErr_SetString(PyExc_ValueError,"P1 block index out of bounds");
                return nullptr;
            }
            const auto i=2*node;
            const double gx=grad[2*j], gy=grad[2*j+1];
            const double x=trial[i], y=trial[i+1], dx=x-u[i], dy=y-u[i+1];
            p+=gx*x; q+=gy*x; r+=gx*y; s+=gy*y;
            dp+=gx*dx; dq+=gy*dx; dr+=gx*dy; ds+=gy*dy;
        }
        p+=1; s+=1;
        if (!(grad[6]>0) || !jaumann(p,q,r,s,dp,dq,dr,ds,mu,nu,mixed,state,next)) {
            PyErr_Format(PyExc_FloatingPointError,"Invalid plane stress trial in triangle %zd",k);
            return nullptr;
        }
        const double P11=p*next[0]+q*next[2], P12=p*next[2]+q*next[1];
        const double P21=r*next[0]+s*next[2], P22=r*next[2]+s*next[1];
        for (int m=0;m<3;++m) {
            const auto node=2*static_cast<Py_ssize_t>(blocks[m]);
            const double gx=grad[2*m], gy=grad[2*m+1];
            force[node]+=grad[6]*(P11*gx+P12*gy);
            force[node+1]+=grad[6]*(P21*gx+P22*gy);
        }
    }
    for (Py_ssize_t i=0;i<size;++i) if (!std::isfinite(force[i])) {
        PyErr_SetString(PyExc_FloatingPointError,"Non-finite internal force");
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyMethodDef methods[]={{"assemble",assemble,METH_VARARGS,nullptr},{nullptr,nullptr,0,nullptr}};
static PyModuleDef module={PyModuleDef_HEAD_INIT,"_plane_triangle",nullptr,-1,methods};
PyMODINIT_FUNC PyInit__plane_triangle() {return PyModule_Create(&module);}
