/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Stable inverse incidence: one writer per node, no atomics and no
 * worker-sized copies of the assembled vector. Rows follow cell order.
 */
typedef struct {
    const int32_t *starts, *entries;
    const double *force, *extra;
    double *out;
    Py_ssize_t first, stop, n;
    int failed;
} NodeGather;

static void *gather_nodes(void *raw) {
    NodeGather *j=raw;
    for(Py_ssize_t i=j->first;i<j->stop;++i) {
        if(!hex_node_force(j->entries,j->starts[i],j->starts[i+1],j->n,
                           j->force,j->extra,j->out+3*i)) {
            j->failed=1;break;
        }
    }
    return NULL;
}

static PyObject *node_gather(NativePool *pool, PyObject *args) {
    PyObject *force,*extra,*offsets,*entries,*out=NULL;
    Py_buffer f={0},e={0};
    if(!PyArg_ParseTuple(args,"OOSS",&force,&extra,&offsets,&entries))return NULL;
    if(native_pool_acquire(pool,pool->count))return NULL;
    if(finite_view(force,&f))goto done;
    if(extra!=Py_None && finite_view(extra,&e))goto done;
    Py_ssize_t nn=PyBytes_GET_SIZE(offsets)/4-1, n=PyBytes_GET_SIZE(entries)/4;
    const int32_t *starts=(const int32_t *)PyBytes_AS_STRING(offsets);
    const int32_t *ids=(const int32_t *)PyBytes_AS_STRING(entries);
    if(nn<1 || nn>PY_SSIZE_T_MAX/24 || n>INT32_MAX || PyBytes_GET_SIZE(offsets)%4 ||
       PyBytes_GET_SIZE(entries)%4 || (uintptr_t)starts%4 || (uintptr_t)ids%4 ||
       starts[0]!=0 || starts[nn]!=n || f.len%24 || f.len/24!=n ||
       (e.obj && e.len!=f.len) || (uintptr_t)f.buf%8 || (uintptr_t)e.buf%8) {
        PyErr_SetString(PyExc_ValueError,"Invalid force or node incidence size");goto done;
    }
    out=PyBytes_FromStringAndSize(NULL,24*nn);
    if(!out)goto done;
    NodeGather jobs[16];
    int workers=pool->count;
    for(int k=0;k<workers;k++)
        jobs[k]=(NodeGather){starts,ids,f.buf,e.buf,(double *)PyBytes_AS_STRING(out),
                             nn*k/workers,nn*(k+1)/workers,n,0};
    Py_BEGIN_ALLOW_THREADS
    native_pool_dispatch(pool,jobs,sizeof(NodeGather),workers,gather_nodes);
    Py_END_ALLOW_THREADS
    for(int k=0;k<workers;k++)if(jobs[k].failed) {
        Py_CLEAR(out);
        PyErr_SetString(PyExc_ValueError,"Invalid index or nonfinite scatter force");break;
    }
done:
    if(f.obj)PyBuffer_Release(&f);
    if(e.obj)PyBuffer_Release(&e);
    pool->busy=0;
    return out;
}
