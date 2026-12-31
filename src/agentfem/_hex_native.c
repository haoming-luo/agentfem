/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Sufficient geometry/orientation screens and ordered nodal force reduction.
 * Uncertified geometry retains the Python/LU/Bernstein reference fallback.
 * No fast-math: finite admission and conservative roundoff guards are required.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <float.h>
#include <stdint.h>
#if DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024
#error Native kernels require IEEE-754 binary64; use the Python fallback.
#endif
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error Native admission requires strict finite arithmetic, not fast-math.
#endif

#include "_hex_affine_native.h"
#include "_screened_jacobians.h"
#include "_triangle_pairs.h"

static PyObject *screen(PyObject *self, PyObject *args) {
    PyObject *objects[5]; Py_buffer b[5] = {{0}};
    if (!PyArg_ParseTuple(args,"OOOOO",&objects[0],&objects[1],&objects[2],&objects[3],&objects[4])) return NULL;
    int acquired=0;
    for (; acquired<5; ++acquired) {
        if (PyObject_GetBuffer(objects[acquired],&b[acquired],PyBUF_CONTIG_RO|PyBUF_FORMAT)<0) goto fail;
    }
    for (int i=0;i<5;++i) {
        Py_ssize_t width=(i==4 ? sizeof(int):sizeof(double));
        if (b[i].itemsize!=width || !b[i].format || strcmp(b[i].format,i==4 ? "i":"d") ||
            (uintptr_t)b[i].buf%width) {
            PyErr_SetString(PyExc_ValueError,"Affine screen requires aligned native float64/int32 buffers");goto fail;
        }
    }
    Py_ssize_t n=b[3].len/(Py_ssize_t)sizeof(double);
    if (b[3].len%sizeof(double) || b[0].len!=n*24*sizeof(double) ||
        b[1].len!=b[0].len || b[2].len!=n*9*sizeof(double) || b[4].len!=24*sizeof(int)) {
        PyErr_SetString(PyExc_ValueError,"Invalid affine screen buffer lengths"); goto fail;
    }
    PyObject *result=PyBytes_FromStringAndSize(NULL,n);
    if (!result) goto fail;
    const double *xx=b[0].buf,*uu=b[1].buf,*ff=b[2].buf,*radius=b[3].buf;
    const int *edges=b[4].buf;
    for (int j=0;j<24;++j) if (edges[j]<0 || edges[j]>=8) {
        Py_DECREF(result); PyErr_SetString(PyExc_ValueError,"Invalid affine edge index");goto fail;
    }
    char *out=PyBytes_AS_STRING(result);
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t k=0;k<n;++k) {
        out[k]=(char)hex_affine_admitted(xx+24*k,uu+24*k,ff+9*k,radius[k],edges);
    }
    Py_END_ALLOW_THREADS
    for(int i=0;i<acquired;++i)PyBuffer_Release(&b[i]);
    return result;
fail:
    for(int i=0;i<acquired;++i)PyBuffer_Release(&b[i]);
    return NULL;
}
static PyObject *orientation(PyObject *self, PyObject *object) {
    Py_buffer b={0};
    if(PyObject_GetBuffer(object,&b,PyBUF_CONTIG_RO|PyBUF_FORMAT)<0)return NULL;
    if(b.itemsize!=sizeof(double) || !b.format || strcmp(b.format,"d") ||
       b.len%(9*sizeof(double)) || (uintptr_t)b.buf%sizeof(double)) {
        PyBuffer_Release(&b);PyErr_SetString(PyExc_ValueError,"Orientation requires aligned native float64 matrices");return NULL;
    }
    Py_ssize_t n=b.len/(9*sizeof(double));
    PyObject *result=PyBytes_FromStringAndSize(NULL,n);
    if(!result){PyBuffer_Release(&b);return NULL;}
    const double *f=b.buf;char *out=PyBytes_AS_STRING(result);
    Py_BEGIN_ALLOW_THREADS
    for(Py_ssize_t k=0;k<n;++k)out[k]=orientation_status(f+9*k);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&b);return result;
}

static PyObject *scatter(PyObject *self, PyObject *args) {
    PyObject *force,*nodes,*extra;Py_ssize_t count;Py_buffer f={0},n={0},e={0};
    if(!PyArg_ParseTuple(args,"OOOn",&force,&nodes,&extra,&count))return NULL;
    if(PyObject_GetBuffer(force,&f,PyBUF_CONTIG_RO|PyBUF_FORMAT)<0)return NULL;
    if(PyObject_GetBuffer(nodes,&n,PyBUF_CONTIG_RO|PyBUF_FORMAT)<0){PyBuffer_Release(&f);return NULL;}
    if(extra!=Py_None && PyObject_GetBuffer(extra,&e,PyBUF_CONTIG_RO|PyBUF_FORMAT)<0)goto error;
    if(count<0 || count>PY_SSIZE_T_MAX/(3*sizeof(double)) || f.itemsize!=sizeof(double) ||
       !f.format || strcmp(f.format,"d") || (n.itemsize!=4 && n.itemsize!=8) ||
       !n.format || (strcmp(n.format,"i") && strcmp(n.format,"l") && strcmp(n.format,"q")) ||
       n.len%n.itemsize || f.len!=n.len/n.itemsize*3*sizeof(double) ||
       (uintptr_t)f.buf%sizeof(double) || (uintptr_t)n.buf%n.itemsize ||
       (extra!=Py_None && (e.len!=f.len || e.itemsize!=sizeof(double) || !e.format ||
         strcmp(e.format,"d") || (uintptr_t)e.buf%sizeof(double)))) {
        PyErr_SetString(PyExc_ValueError,"Scatter requires aligned float64 forces and signed node indices");goto error;
    }
    PyObject *result=PyBytes_FromStringAndSize(NULL,count*3*sizeof(double));
    if(!result)goto error;
    double *out=(double *)PyBytes_AS_STRING(result);
    memset(out,0,count*3*sizeof(double));
    const double *forces=f.buf,*additional=e.buf;
    Py_ssize_t points=n.len/n.itemsize;int valid=1;
    Py_BEGIN_ALLOW_THREADS
    for(Py_ssize_t p=0;p<points;++p) {
        int64_t id=n.itemsize==4 ? ((const int32_t *)n.buf)[p]:((const int64_t *)n.buf)[p];
        if(id<0 || id>=count){valid=0;break;}
        for(int i=0;i<3;++i) {
            double a=forces[3*p+i],b=additional ? additional[3*p+i]:0.;
            /* Match bincount's node-wise input order and addition of contributions. */
            out[3*id+i]+=additional ? a+b:a;
        }
    }
    /* Under strict IEEE addition a nonfinite contribution cannot become finite.
       Check once per assembled component, including any overflow in the sum. */
    for(Py_ssize_t p=0;valid && p<3*count;++p)if(!isfinite(out[p]))valid=0;
    Py_END_ALLOW_THREADS
    if(!valid){Py_DECREF(result);PyErr_SetString(PyExc_ValueError,"Invalid index or nonfinite scatter force");goto error;}
    PyBuffer_Release(&f);PyBuffer_Release(&n);if(e.obj)PyBuffer_Release(&e);return result;
error:
    PyBuffer_Release(&f);PyBuffer_Release(&n);if(e.obj)PyBuffer_Release(&e);return NULL;
}

#include "_finite_snapshot.h"

/* A load-free interval still needs a finite displacement increment. Avoid
 * storing a full difference vector when neither endpoint consumes it. */
static PyObject *finite_difference(PyObject *self, PyObject *args) {
    PyObject *a, *b, *result=NULL;
    Py_buffer u={0}, v={0};
    if (!PyArg_ParseTuple(args,"OO",&a,&b)) return NULL;
    if (finite_view(a,&u)<0 || finite_view(b,&v)<0) goto done;
    if (u.ndim!=1 || v.ndim!=1 || u.len!=v.len || (uintptr_t)u.buf%8 || (uintptr_t)v.buf%8) {
        PyErr_SetString(PyExc_ValueError,"Expected matching aligned float64 vectors");
        goto done;
    }
    const double *x=u.buf, *y=v.buf;
    int valid=1;
    for (Py_ssize_t i=0;i<u.len/8;++i) valid &= isfinite(x[i]-y[i]);
    result=PyBool_FromLong(valid);
done:
    if (u.obj) PyBuffer_Release(&u);
    if (v.obj) PyBuffer_Release(&v);
    return result;
}

/* Compare a live field against a detached trial without materialising either
 * a second trace or a boolean mask. IEEE equality, not bit identity: +0 and
 * -0 match; even an identical NaN must not pass. The GIL stays on the owner. */
static PyObject *trial_fields(PyObject *args, int gather) {
    PyObject *live, *trial = NULL, *map = Py_None, *result = NULL;
    Py_buffer u = {0}, v = {0}, ids = {0};
    if (gather) {
        if (!PyArg_ParseTuple(args, "OO", &live, &map)) return NULL;
    } else if (!PyArg_ParseTuple(args, "OO|O", &live, &trial, &map)) return NULL;
    if (finite_view(live, &u) < 0 || (!gather && finite_view(trial, &v) < 0)) goto done;
    if ((uintptr_t)u.buf % 8 || (uintptr_t)v.buf % 8) {
        PyErr_SetString(PyExc_ValueError, "Unaligned displacement field");
        goto done;
    }
    const double *x = u.buf, *y = v.buf;
    unsigned int changed = 0;
    if (!gather && map == Py_None) {
        if (u.len != v.len || u.ndim != v.ndim) changed = 1;
        for (int i=0; !changed && i<u.ndim; ++i) changed |= u.shape[i] != v.shape[i];
        if (!changed)
            for (Py_ssize_t i=0; i<u.len/8; ++i) changed |= x[i] != y[i];
    } else {
        if (PyObject_GetBuffer(map, &ids, PyBUF_CONTIG_RO | PyBUF_FORMAT) < 0) goto done;
        if (ids.ndim != 1 || ids.itemsize != 8 || (uintptr_t)ids.buf % 8 ||
                !ids.format || (strcmp(ids.format, "l") && strcmp(ids.format, "q")) ||
                u.ndim != 2 || u.shape[1] != 3 || ids.len > PY_SSIZE_T_MAX/3 ||
                (!gather && (v.ndim != 2 || v.shape[1] != 3 || v.len/24 != ids.len/8))) {
            PyErr_SetString(PyExc_ValueError, "Expected nodal triples and int64 trace indices");
            goto done;
        }
        if (gather && !(result = PyBytes_FromStringAndSize(NULL, 3*ids.len))) goto done;
        for (Py_ssize_t i=0; i<ids.len/8; ++i) {
            int64_t index;
            memcpy(&index, (const char *)ids.buf+8*i, 8);
            if (index < 0 || index >= u.len/24) {
                Py_CLEAR(result);
                PyErr_SetString(PyExc_IndexError, "Trace index outside displacement field");
                goto done;
            }
            if (gather) memcpy(PyBytes_AS_STRING(result)+24*i, x+3*index, 24);
            else for (int k=0; k<3; ++k) changed |= x[3*index+k] != y[3*i+k];
        }
    }
    if (!gather) result = PyBool_FromLong(!changed);
done:
    if (ids.obj) PyBuffer_Release(&ids);
    if (v.obj) PyBuffer_Release(&v);
    if (u.obj) PyBuffer_Release(&u);
    return result;
}
static PyObject *trial_matches(PyObject *self, PyObject *args) {
    return trial_fields(args, 0);
}
static PyObject *trace_snapshot(PyObject *self, PyObject *args) {
    return trial_fields(args, 1);
}
/* Central difference on disjoint real arrays. Keep the NumPy expression
 * order (strict FP, contraction disabled). Returning false asks the caller
 * to replay exceptional arithmetic under the user's NumPy error policy. */
static PyObject *explicit_update(PyObject *self, PyObject *args) {
    Py_buffer views[4]={{0}};
    PyObject *objects[4]={NULL};
    Py_ssize_t argc=PyTuple_GET_SIZE(args);
    double c=0.,d=0.;
    if(argc!=3 && argc!=4 && argc!=6) {
        PyErr_SetString(PyExc_TypeError,"Expected residual, velocity or displacement update");
        return NULL;
    }
    if(!PyArg_ParseTuple(args,"OOO|dOd",objects,objects+1,objects+2,&c,objects+3,&d))return NULL;
    int count=argc==6?4:3, valid=1;
    for(int j=0;j<count;j++) {
        if(finite_view(objects[j],views+j)<0)goto done;
        uintptr_t a=(uintptr_t)views[0].buf, b=(uintptr_t)views[j].buf;
        if((!j && views[j].readonly) || views[j].len!=views[0].len || b%sizeof(double) ||
           (j && (a>b ? a-b : b-a)<(uintptr_t)views[0].len)) {
            PyErr_SetString(PyExc_ValueError,"Explicit update needs aligned, matching arrays and a disjoint writable output");
            goto done;
        }
    }
    Py_ssize_t n=views[0].len/sizeof(double);
    double *dst=views[0].buf;
    const double *x=views[1].buf,*y=views[2].buf,*z=views[3].buf;
    Py_BEGIN_ALLOW_THREADS
    for(Py_ssize_t i=0;i<n;i++) {
        double value=argc==3 ? -x[i]*y[i] : x[i]+c*y[i];
        if(z)value+=d*z[i];
        dst[i]=value;
        valid &= isfinite(value);
    }
    Py_END_ALLOW_THREADS
done:
    for(int j=0;j<count;j++)if(views[j].obj)PyBuffer_Release(views+j);
    if(PyErr_Occurred())return NULL;
    return PyBool_FromLong(valid);
}

enum SnapshotKind { CHECK_ONLY, WRITABLE_COPY, FROZEN_COPY };

static PyObject *scan_finite(PyObject *object, enum SnapshotKind kind) {
    Py_buffer b={0};
    if(finite_view(object,&b)<0)return NULL;
    PyObject *result=NULL;
    unsigned char *dest=NULL;
    if(kind==WRITABLE_COPY) {
        result=PyByteArray_FromStringAndSize(NULL,b.len);
        if(result)dest=(unsigned char *)PyByteArray_AS_STRING(result);
    } else if(kind==FROZEN_COPY) {
        result=PyBytes_FromStringAndSize(NULL,b.len);
        if(result)dest=(unsigned char *)PyBytes_AS_STRING(result);
    }
    if(kind!=CHECK_ONLY && !result) { PyBuffer_Release(&b); return NULL; }
    int valid;
    Py_BEGIN_ALLOW_THREADS
    valid=finite_copy(b.buf,dest,b.len/sizeof(double));
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&b);
    if(kind==CHECK_ONLY)return PyBool_FromLong(valid);
    if(!valid) { Py_DECREF(result); Py_RETURN_NONE; }
    return result;
}

static PyObject *all_finite(PyObject *self, PyObject *object) {
    return scan_finite(object,CHECK_ONLY);
}

static PyObject *finite_snapshot(PyObject *self, PyObject *object) {
    return scan_finite(object,WRITABLE_COPY);
}

static PyObject *frozen_finite(PyObject *self, PyObject *object) {
    return scan_finite(object,FROZEN_COPY);
}

static PyObject *symmetric_stress(PyObject *self, PyObject *object) {
    Py_buffer b={0};
    if(PyObject_GetBuffer(object,&b,PyBUF_CONTIG_RO|PyBUF_FORMAT)<0)return NULL;
    if(b.itemsize!=sizeof(double) || !b.format ||
       (strcmp(b.format,"d") && strcmp(b.format,"=d")) || b.len%72 ||
       b.ndim!=3 || b.shape[1]!=3 || b.shape[2]!=3) {
        PyBuffer_Release(&b);PyErr_SetString(PyExc_ValueError,"Stress scan requires (n,3,3) native float64 storage");return NULL;
    }
    const unsigned char *data=b.buf;Py_ssize_t n=b.len/72;int valid=1;
    Py_BEGIN_ALLOW_THREADS
    for(Py_ssize_t i=0;i<n && valid;++i) {
        /* memcpy also admits byte-backed unaligned immutable payloads. */
        double s[9],scale=DBL_MIN;memcpy(s,data+72*i,72);
        for(int j=0;j<9;++j) {
            if(!isfinite(s[j])) {valid=0;break;}
            scale=fmax(scale,fabs(s[j]));
        }
        double tolerance=1.e-12*scale;
        if(fabs(s[1]-s[3])>tolerance || fabs(s[2]-s[6])>tolerance ||
           fabs(s[5]-s[7])>tolerance) valid=0;
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&b);return PyBool_FromLong(valid);
}

#include "_hex_work.h"

static PyObject *determinants(PyObject *self, PyObject *object) {
    Py_buffer b={0};
    if(PyObject_GetBuffer(object,&b,PyBUF_CONTIG_RO|PyBUF_FORMAT)<0)return NULL;
    if(b.itemsize!=8 || !b.format || strcmp(b.format,"d") || b.len%72 || (uintptr_t)b.buf%8) {
        PyBuffer_Release(&b);PyErr_SetString(PyExc_ValueError,"Determinants require aligned native float64 matrices");return NULL;
    }
    Py_ssize_t count=b.len/72;
    PyObject *values=PyBytes_FromStringAndSize(NULL,count*8),*states=PyBytes_FromStringAndSize(NULL,count);
    if(!values || !states){Py_XDECREF(values);Py_XDECREF(states);PyBuffer_Release(&b);return NULL;}
    double *out=(double *)PyBytes_AS_STRING(values);char *status=PyBytes_AS_STRING(states);const double *f=b.buf;
    Py_BEGIN_ALLOW_THREADS
    screened_jacobians(f,count,out,status);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&b);return Py_BuildValue("NN",values,states);
}

#include "_hex_body_native.h"

/* The caller separately certifies |X| <= DBL_MAX/2 on immutable reference
 * coordinates. Then |u| <= DBL_MAX/2 proves X + u finite on every axis.
 * An inconclusive result must use the ordinary summed-coordinate screen. */
static PyObject *bounded_motion(PyObject *self, PyObject *args) {
    PyObject *motion;
    Py_buffer u={0};
    int axis;
    double budget;
    if(!PyArg_ParseTuple(args,"Oid",&motion,&axis,&budget))return NULL;
    if(finite_view(motion,&u)<0)return NULL;
    if(axis<0 || axis>2 || !isfinite(budget) || budget<=0 ||
       u.len%24 || (uintptr_t)u.buf%8) {
        PyBuffer_Release(&u);
        PyErr_SetString(PyExc_ValueError,"Invalid nodal motion screen");return NULL;
    }
    const double *du=u.buf;
    double limit[3]={DBL_MAX/2,DBL_MAX/2,DBL_MAX/2};
    limit[axis]=fmin(budget,limit[axis]);
    unsigned int invalid=0;
    Py_BEGIN_ALLOW_THREADS
    for(Py_ssize_t k=0;k<u.len/8;k+=3)
        for(int j=0;j<3;j++)invalid |= !(fabs(du[k+j])<=limit[j]);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&u);
    return PyBool_FromLong(!invalid);
}

/* Check *all* nodes (including those outside a reduced rigid trace), without
 * allocating either the current configuration or a vector of projections.
 * Only for a signed Cartesian direction, so there is no dot-product drift. */
static PyObject *bounded_shift(PyObject *self, PyObject *args) {
    Py_buffer u={0}, x={0};
    PyObject *motion,*reference;
    int axis;
    double budget;
    if(!PyArg_ParseTuple(args,"OOid",&motion,&reference,&axis,&budget))return NULL;
    if(PyObject_GetBuffer(motion,&u,PyBUF_CONTIG_RO|PyBUF_FORMAT)<0)return NULL;
    if(PyObject_GetBuffer(reference,&x,PyBUF_CONTIG_RO|PyBUF_FORMAT)<0){
        PyBuffer_Release(&u);return NULL;
    }
    if(axis<0 || axis>2 || !isfinite(budget) || budget<=0 ||
       u.len!=x.len || u.len%24 || u.itemsize!=8 || x.itemsize!=8 ||
       !u.format || !x.format || strcmp(u.format,"d") || strcmp(x.format,"d") ||
       (uintptr_t)u.buf%8 || (uintptr_t)x.buf%8) {
        PyBuffer_Release(&u);PyBuffer_Release(&x);
        PyErr_SetString(PyExc_ValueError,"Invalid nodal shift screen");return NULL;
    }
    const double *du=u.buf, *ref=x.buf;
    unsigned int invalid=0;
    Py_BEGIN_ALLOW_THREADS
    for(Py_ssize_t k=0;k<u.len/8;k+=3) {
        invalid |= fabs(du[k+axis])>budget;
        for(int j=0;j<3;j++)invalid |= !isfinite(ref[k+j]+du[k+j]);
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&u);PyBuffer_Release(&x);
    return PyBool_FromLong(!invalid);
}

static PyMethodDef methods[]={
    {"_triangle_pairs",triangle_pairs,METH_VARARGS,"Project indexed point-triangle pairs in FP64."},
    {"_triangle_boxes",triangle_boxes,METH_VARARGS,"Bounded traversal of the point-triangle BVH."},
    {"_triangle_window",triangle_window,METH_VARARGS,"Project a certified window of triangle candidates."},
    {"bounded_shift",bounded_shift,METH_VARARGS,"Check finite current positions and Cartesian travel."},
    {"_bounded_motion",bounded_motion,METH_VARARGS,"Screen Cartesian travel and coordinate headroom."},
    {"_trial_matches",trial_matches,METH_VARARGS,"Compare a field or indexed nodal triples to a trial."},
    {"_trace_snapshot",trace_snapshot,METH_VARARGS,"Gather indexed triples directly into immutable storage."},
    {"_finite_difference",finite_difference,METH_VARARGS,"Check a displacement increment without storing it."},
    {"body_response",body_response,METH_VARARGS,"Material-independent Piola, Hex8 force and hourglass contraction."},
    {"affine_screen",screen,METH_VARARGS,"Conservative cell-local affine certificate mask."},
    {"orientation_screen",orientation,METH_O,"Near-identity orientation: 1 admitted, 0 use LU, 2 nonfinite."},
    {"scatter",scatter,METH_VARARGS,"Ordered finite nodal force reduction."},
    {"all_finite",all_finite,METH_O,"Exact binary64 finite scan without temporary masks."},
    {"_explicit_update",explicit_update,METH_VARARGS,"Internal central-difference vector updates."},
    {"_frozen_finite",frozen_finite,METH_O,"Checked immutable binary64 payload, or None."},
    {"finite_snapshot",finite_snapshot,METH_O,"Detached binary64 snapshot, or None for nonfinite input."},
    {"symmetric_stress",symmetric_stress,METH_O,"Finite symmetric Cauchy stress scan with the core relative tolerance."},
    {"cell_work",cell_work,METH_VARARGS,"Pairwise force-displacement work blocks with checked indices."},
    {"determinants",determinants,METH_O,"Six-product determinants with finite/cancellation/LU flags."},
    {NULL,NULL,0,NULL}};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,"_hex_native",NULL,-1,methods};
PyMODINIT_FUNC PyInit__hex_native(void){return PyModule_Create(&module);}
