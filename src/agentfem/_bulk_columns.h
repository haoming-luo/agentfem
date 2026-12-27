/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Current density and characteristic length share the admitted Jacobian.
 * Publish detached transport columns only after all workers have joined.
 */
typedef struct {
    const double *jacobian;
    double *density, *length;
    double rho0, length0;
    Py_ssize_t start, stop;
    int valid;
} BulkColumns;

static void *bulk_range(void *raw) {
    BulkColumns *job=raw;
    int valid=1;
    for(Py_ssize_t i=job->start;i<job->stop;i++) {
        double j=job->jacobian[i];
        if(!(j>0.) || !isfinite(j)) { valid=0; continue; }
        double rho=job->rho0/j, length=job->length0*cbrt(j);
        valid &= isfinite(rho) & (rho>0.) & isfinite(length) & (length>0.);
        job->density[i]=rho;
        job->length[i]=length;
    }
    job->valid=valid;
    return NULL;
}

static PyObject *bulk_columns(NativePool *pool, PyObject *args) {
    double rho0,length0;
    PyObject *input,*rho=NULL,*length=NULL,*result=NULL;
    Py_buffer view={0};
    if(!PyArg_ParseTuple(args,"Odd",&input,&rho0,&length0))return NULL;
    int workers=pool->count;
    if(native_pool_acquire(pool,workers))return NULL;
    if(finite_view(input,&view))goto done;
    if((uintptr_t)view.buf%8 || view.ndim!=1 || !(rho0>0.) || !(length0>0.)
            || !isfinite(rho0) || !isfinite(length0)) {
        PyErr_SetString(PyExc_ValueError,"Invalid bulk viscosity inputs");
        goto done;
    }
    rho=PyBytes_FromStringAndSize(NULL,view.len);
    length=PyBytes_FromStringAndSize(NULL,view.len);
    if(!rho || !length)goto done;
    BulkColumns jobs[16];
    Py_ssize_t n=view.len/8, block=n/workers;
    for(int i=0;i<workers;i++)
        jobs[i]=(BulkColumns){view.buf,(double *)PyBytes_AS_STRING(rho),
            (double *)PyBytes_AS_STRING(length),rho0,length0,block*i,i==workers-1?n:block*(i+1),0};
    Py_BEGIN_ALLOW_THREADS
    native_pool_dispatch(pool,jobs,sizeof(BulkColumns),workers,bulk_range);
    Py_END_ALLOW_THREADS
    for(int i=0;i<workers;i++)if(!jobs[i].valid) {
        result=Py_NewRef(Py_None);  /* Let the original policy diagnose the bad row. */
        goto done;
    }
    result=PyTuple_Pack(2,rho,length);
done:
    Py_XDECREF(rho);
    Py_XDECREF(length);
    if(view.obj)PyBuffer_Release(&view);
    pool->busy=0;
    return result;
}
