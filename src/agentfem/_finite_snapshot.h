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
typedef struct {
    Py_buffer *views;
    unsigned char **dest;
    int count, start, stride, valid;
} SnapshotJob;

static void *copy_snapshot_fields(void *raw) {
    SnapshotJob *job=raw;
    job->valid=1;
    for(int i=job->start;i<job->count;i+=job->stride) {
        Py_buffer *b=job->views+i;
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
    unsigned char *dest[16];
    SnapshotJob jobs[16];
    PyObject *result=PyTuple_New(n);
    if(!result)goto done;
    for(int i=0;i<n;i++) {
        if(finite_view(PyTuple_GET_ITEM(arrays,i),views+i)<0)goto error;
        PyObject *data=PyByteArray_FromStringAndSize(NULL,views[i].len);
        if(!data)goto error;
        PyTuple_SET_ITEM(result,i,data);
        dest[i]=(unsigned char *)PyByteArray_AS_STRING(data);
    }
    for(int i=0;i<active;i++)jobs[i]=(SnapshotJob){views,dest,n,i,active,0};
    Py_BEGIN_ALLOW_THREADS
    native_pool_dispatch(pool,jobs,sizeof(SnapshotJob),active,copy_snapshot_fields);
    Py_END_ALLOW_THREADS
    for(int i=0;i<active;i++)if(!jobs[i].valid) {
        Py_CLEAR(result);
        result=Py_NewRef(Py_None);
        break;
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
