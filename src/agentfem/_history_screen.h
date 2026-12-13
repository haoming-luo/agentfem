/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Dispatch the same trusted, point-local Fortran admission screens as the
 * serial binding. Each worker fills its own span in original point order.
 * No access to state publication, callbacks, or solver-owned arrays.
 */
typedef void (*StateScreen)(int,const double *,int *);
typedef void (*StretchScreen)(int,const double *,const double *,int *);
typedef struct {
    StateScreen state;
    StretchScreen stretch;
    int count;
    const double *first,*second;
    int *output;
} ScreenRange;

static void *screen_range(void *data) {
    const ScreenRange *job=data;
    if(job->stretch)
        job->stretch(job->count,job->first,job->second,job->output);
    else
        job->state(job->count,job->first,job->output);
    return NULL;
}

static PyObject *screen_history(NativePool *pool, PyObject *args) {
    unsigned long long address;
    PyObject *a,*b;
    Py_ssize_t width;
    if(!PyArg_ParseTuple(args,"KnOO",&address,&width,&a,&b))return NULL;
    int stretch=b!=Py_None;
    if(!address || width<1 || width>INT_MAX || (stretch && width!=9)) {
        PyErr_SetString(PyExc_ValueError,"Invalid material screen binding");return NULL;
    }
    /* A material repair runs inside an acquired body operation. Leave its
     * validation to the original synchronous call, never re-enter the pool. */
    if(pool->busy)Py_RETURN_NONE;
    if(native_pool_acquire(pool,pool->count))return NULL;
    PyObject *result=NULL;
    Py_buffer inputs[2]={{0}};
    Py_ssize_t count=0;
    for(int j=0;j<=stretch;++j) {
        Py_buffer *v=inputs+j;
        if(PyObject_GetBuffer(j?b:a,v,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT))goto done;
        if(v->itemsize!=8 || !v->format || strcmp(v->format,"d") ||
           (uintptr_t)v->buf%8 || v->ndim!=(stretch?3:2) ||
           (stretch ? (v->shape[1]!=3 || v->shape[2]!=3) : v->shape[1]!=width) ||
           v->shape[0]<1 || v->shape[0]>INT_MAX || (j && v->shape[0]!=count) ||
           v->len%8 || v->len/8!=v->shape[0]*width) {
            PyErr_SetString(PyExc_ValueError,"Invalid material screen layout");goto done;
        }
        count=v->shape[0];
    }
    result=PyBytes_FromStringAndSize(NULL,count*sizeof(int));
    if(!result)goto done;
    ScreenRange jobs[16];
    int workers=(int)(count<pool->count ? count : pool->count);
    for(int i=0;i<workers;i++) {
        Py_ssize_t start=count*i/workers;
        jobs[i]=(ScreenRange){
            .state=stretch ? NULL : (StateScreen)(uintptr_t)address,
            .stretch=stretch ? (StretchScreen)(uintptr_t)address : NULL,
            .count=(int)(count*(i+1)/workers-start),
            .first=(const double *)inputs[0].buf+start*width,
            .second=stretch ? (const double *)inputs[1].buf+start*width : NULL,
            .output=(int *)PyBytes_AS_STRING(result)+start};
    }
    Py_BEGIN_ALLOW_THREADS
    native_pool_dispatch(pool,jobs,sizeof(ScreenRange),workers,screen_range);
    Py_END_ALLOW_THREADS
done:
    for(int j=0;j<=stretch;++j)if(inputs[j].obj)PyBuffer_Release(inputs+j);
    pool->busy=0;
    return result;
}
