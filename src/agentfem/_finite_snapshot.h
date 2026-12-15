/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Native binary64 payloads. Validate the bits that actually reached rollback
 * storage. memcpy avoids assuming alignment for an arbitrary PEP 3118 view.
 */
static inline int finite_copy(const unsigned char *data, unsigned char *dest,
                              Py_ssize_t n) {
    unsigned int invalid=0;
    for(Py_ssize_t i=0;i<n;++i) {
        uint64_t bits;memcpy(&bits,data+8*i,8);
        if(dest)memcpy(dest+8*i,&bits,8);
        invalid |= (bits & UINT64_C(0x7ff0000000000000)) == UINT64_C(0x7ff0000000000000);
    }
    return !invalid;
}

static int finite_view(PyObject *object, Py_buffer *b) {
    if(PyObject_GetBuffer(object,b,PyBUF_CONTIG_RO|PyBUF_FORMAT)<0)return -1;
    if(b->itemsize!=sizeof(double) || !b->format ||
       (strcmp(b->format,"d") && strcmp(b->format,"=d")) || b->len%sizeof(double)) {
        PyBuffer_Release(b);
        PyErr_SetString(PyExc_ValueError,"Finite scan requires native float64 storage");
        return -1;
    }
    return 0;
}

#ifdef AFM_WORK_POOL
/* The increment drives the work check, the secant drives bulk damping.
 * Produce both from the same subtraction, without a mutable field copy. */
typedef struct {
    const double *current, *accepted;
    double *increment, *velocity;
    double dt;
    Py_ssize_t first, end;
    int valid;
} SecantJob;

static void *compute_secant(void *raw) {
    SecantJob *j=raw;
    int valid=1;
    for(Py_ssize_t i=j->first;i<j->end;i++) {
        double du=j->current[i]-j->accepted[i];
        double v=du/j->dt;
        j->increment[i]=du;
        j->velocity[i]=v;
        valid &= isfinite(du) & isfinite(v);
    }
    j->valid=valid;
    return NULL;
}

static PyObject *secant_fields(NativePool *pool,PyObject *args) {
    PyObject *current,*accepted,*du=NULL,*velocity=NULL,*result=NULL;
    Py_buffer a={0},b={0};
    double dt;
    if(!PyArg_ParseTuple(args,"OOd",&current,&accepted,&dt))return NULL;
    int workers=pool->count;
    if(native_pool_acquire(pool,workers))return NULL;
    if(finite_view(current,&a)<0 || finite_view(accepted,&b)<0)goto done;
    if(!isfinite(dt) || dt<=0 || a.len!=b.len || (uintptr_t)a.buf%8 || (uintptr_t)b.buf%8) {
        PyErr_SetString(PyExc_ValueError,"Secant requires aligned matching fields and positive finite dt");
        goto done;
    }
    du=PyBytes_FromStringAndSize(NULL,a.len);
    if(!du)goto done;
    velocity=PyBytes_FromStringAndSize(NULL,a.len);
    if(!velocity)goto done;
    SecantJob jobs[16];
    Py_ssize_t n=a.len/sizeof(double);
    for(int i=0;i<workers;i++) {
        jobs[i]=(SecantJob){a.buf,b.buf,(double *)PyBytes_AS_STRING(du),
            (double *)PyBytes_AS_STRING(velocity),dt,n*i/workers,n*(i+1)/workers,0};
    }
    Py_BEGIN_ALLOW_THREADS
    native_pool_dispatch(pool,jobs,sizeof(SecantJob),workers,compute_secant);
    Py_END_ALLOW_THREADS
    for(int i=0;i<workers;i++)if(!jobs[i].valid) {
        /* Replay through NumPy to preserve the caller's error policy. */
        result=Py_NewRef(Py_None);
        goto done;
    }
    result=PyTuple_Pack(2,du,velocity);
done:
    Py_XDECREF(du);
    Py_XDECREF(velocity);
    if(a.obj)PyBuffer_Release(&a);
    if(b.obj)PyBuffer_Release(&b);
    pool->busy=0;
    return result;
}

typedef struct {
    Py_buffer *views;
    unsigned char **dest;
    int *different;
    int count, start, stride, valid;
} SnapshotJob;

static void *copy_snapshot_fields(void *raw) {
    SnapshotJob *job=raw;
    job->valid=1;
    for(int i=job->start;i<job->count;i+=job->stride) {
        Py_buffer *b=job->views+i;
        /* In a dynamics snapshot the last three fields are usually exact
         * mirrors of u,v,a. Compare the bits (including signed zero). Their
         * partners are still scanned; equality never admits a nonfinite row. */
        if(job->count==7 && i>=4) {
            if(b->len!=job->views[i-4].len ||
               (b->len && memcmp(b->buf,job->views[i-4].buf,b->len)))
                job->different[i-4]=1;
            continue;
        }
        job->valid &= finite_copy(b->buf,job->dest[i],b->len/sizeof(double));
    }
    return NULL;
}

/* The main thread owns every Python object. A worker copies complete fields.
 * No partial snapshot escapes if any field fails or a worker finds a NaN. */
static PyObject *snapshot_fields(NativePool *pool, PyObject *arrays) {
    if(!PyTuple_Check(arrays) || PyTuple_GET_SIZE(arrays)<1 || PyTuple_GET_SIZE(arrays)>16) {
        PyErr_SetString(PyExc_ValueError,"Expected 1..16 fields");
        return NULL;
    }
    int n=(int)PyTuple_GET_SIZE(arrays);
    int active=n<pool->count?n:pool->count;
    if(native_pool_acquire(pool,active))return NULL;
    Py_buffer views[16]={{0}};
    unsigned char *dest[16]={0};
    int different[3]={0};
    SnapshotJob jobs[16];
    PyObject *result=PyTuple_New(n);
    if(!result)goto done;
    for(int i=0;i<n;i++) {
        if(finite_view(PyTuple_GET_ITEM(arrays,i),views+i)<0)goto error;
        if(n==7 && i>=4)continue;
        PyObject *data=PyBytes_FromStringAndSize(NULL,views[i].len);
        if(!data)goto error;
        PyTuple_SET_ITEM(result,i,data);
        dest[i]=(unsigned char *)PyBytes_AS_STRING(data);
    }
    for(int i=0;i<active;i++)jobs[i]=(SnapshotJob){views,dest,different,n,i,active,0};
    Py_BEGIN_ALLOW_THREADS
    native_pool_dispatch(pool,jobs,sizeof(SnapshotJob),active,copy_snapshot_fields);
    Py_END_ALLOW_THREADS
    for(int i=0;i<active;i++)if(!jobs[i].valid) {
        Py_CLEAR(result);
        result=Py_NewRef(Py_None);
        goto done;
    }
    /* Publish independent array views of one immutable payload per match. */
    for(int i=4;n==7 && i<n;i++) {
        if(!different[i-4]) {
            PyTuple_SET_ITEM(result,i,Py_NewRef(PyTuple_GET_ITEM(result,i-4)));
            continue;
        }
        PyObject *data=PyBytes_FromStringAndSize(NULL,views[i].len);
        if(!data)goto error;
        PyTuple_SET_ITEM(result,i,data);
        if(!finite_copy(views[i].buf,(unsigned char *)PyBytes_AS_STRING(data),views[i].len/8)) {
            Py_CLEAR(result);
            result=Py_NewRef(Py_None);
            goto done;
        }
    }
    goto done;
error:
    Py_CLEAR(result);
done:
    for(int i=0;i<n;i++)if(views[i].obj)PyBuffer_Release(views+i);
    pool->busy=0;
    return result;
}
#endif
