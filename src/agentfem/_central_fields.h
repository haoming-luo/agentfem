/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Independent central-difference rows. No scatter, publication or constraints
 * here. The owner waits for all slices and retries the ordinary operations on
 * nonfinite arithmetic. Outputs are scratch, never current accepted fields.
 */
typedef struct {
    const double *x, *y, *z;
    double *first, *second, *saved;
    Py_ssize_t begin, end;
    double dt, correction;
    int valid;
} CentralRows;

static void *central_rows(void *raw) {
    CentralRows *r=raw;
    int valid=1;
    const double half=0.5*r->dt;
    if(r->saved) {
        for(Py_ssize_t i=r->begin;i<r->end;++i) {
            const double residual=r->x[i], a=-residual*r->y[i];
            const double v=r->z[i]+half*a;
            r->saved[i]=residual;
            r->first[i]=a;
            r->second[i]=v;
            valid &= isfinite(a) & isfinite(v);
        }
    } else {
        for(Py_ssize_t i=r->begin;i<r->end;++i) {
            const double v=r->y[i], a=r->z[i];
            const double u=(r->x[i]+r->dt*v)+r->correction*a;
            const double mid=v+half*a;
            r->first[i]=u;
            r->second[i]=mid;
            valid &= isfinite(u) & isfinite(mid);
        }
    }
    r->valid=valid;
    return NULL;
}

static PyObject *central_fields(NativePool *pool, PyObject *args) {
    double dt,correction;
    PyObject *obj[6]={NULL};
    if(!PyArg_ParseTuple(args,"ddOOOOO|O",&dt,&correction,obj,obj+1,obj+2,obj+3,obj+4,obj+5))
        return NULL;
    int count=obj[5]?6:5, workers=pool->count;
    if(pool->closed || pool->busy || pool->process!=getpid())Py_RETURN_FALSE;
    if(native_pool_acquire(pool,workers))return NULL;
    Py_buffer b[6]={{0}};
    int valid=1;
    for(int i=0;i<count;i++) {
        if(finite_view(obj[i],b+i)<0)goto done;
        uintptr_t p=(uintptr_t)b[i].buf;
        if(b[i].len!=b[0].len || p%8 || b[i].ndim!=1 || (i>=3 && b[i].readonly)) {
            PyErr_SetString(PyExc_ValueError,"Expected aligned central-difference vectors and writable destinations");
            goto done;
        }
        if(i>=3)for(int j=0;j<i;j++) {
            uintptr_t q=(uintptr_t)b[j].buf;
            if((p>q?p-q:q-p)<(uintptr_t)b[0].len) {
                PyErr_SetString(PyExc_ValueError,"Overlapping central-difference destinations");
                goto done;
            }
        }
    }
    Py_ssize_t n=b[0].len/sizeof(double);
    CentralRows jobs[16];
    for(int i=0;i<workers;i++)jobs[i]=(CentralRows){
        b[0].buf,b[1].buf,b[2].buf,b[3].buf,b[4].buf,b[5].buf,
        n*i/workers,n*(i+1)/workers,dt,correction,0};
    Py_BEGIN_ALLOW_THREADS
    native_pool_dispatch(pool,jobs,sizeof(CentralRows),workers,central_rows);
    Py_END_ALLOW_THREADS
    for(int i=0;i<workers;i++)valid &= jobs[i].valid;
done:
    for(int i=0;i<count;i++)if(b[i].obj)PyBuffer_Release(b+i);
    pool->busy=0;
    if(PyErr_Occurred())return NULL;
    return PyBool_FromLong(valid);
}
