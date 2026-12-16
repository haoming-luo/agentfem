/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * One checked force/increment contraction for serial and pooled execution.
 */
enum { HEX_WORK_BLOCK = 1024 };
/* Same adjacent-pair tree as the reference, including padding at length 3. */
static inline double sum_eight(const double *v) {
    return ((v[0]+v[1])+(v[2]+v[3]))+((v[4]+v[5])+(v[6]+v[7]));
}

static inline double sum_hex_components(const double *v) {
    return (sum_eight(v)+sum_eight(v+8))+(sum_eight(v+16)+0.);
}

/* Preserve the same pairwise summation tree and tail padding when computing
 * the products at force production instead of in a separate traversal. */
static inline void reduce_work_block(double *sums,double *absolute,Py_ssize_t count) {
    for(Py_ssize_t count2=count;count2>1;count2=(count2+1)/2)for(Py_ssize_t a=0;a<(count2+1)/2;++a) {
        sums[a]=sums[2*a]+(2*a+1<count2 ? sums[2*a+1]:0.);
        absolute[a]=absolute[2*a]+(2*a+1<count2 ? absolute[2*a+1]:0.);
    }
}

typedef struct {
    Py_ssize_t first,stop,cells,width,nn;
    const Py_buffer *nodes;
    const double *forces,*motion;
    double *signed_out,*absolute_out;
    int invalid;
} WorkRange;

/* Partition only between blocks; the reduction tree inside each block and
 * the order of the two output arrays must be independent of worker count. */
static void *work_range(void *raw) {
    WorkRange *j=raw;
    const Py_ssize_t cells=j->cells,width=j->width,nn=j->nn;
    const Py_buffer n=*j->nodes;
    const double *forces=j->forces,*motion=j->motion;
    double *signed_out=j->signed_out,*absolute_out=j->absolute_out;
    int valid=1;
    for(Py_ssize_t block=j->first;block<j->stop && valid;++block) {
        Py_ssize_t begin=block*width;
        double sums[HEX_WORK_BLOCK],absolute[HEX_WORK_BLOCK];Py_ssize_t count=cells-begin;if(count>width)count=width;
        for(Py_ssize_t i=0;i<count && valid;++i) {
            double products[24],magnitudes[24];
            for(int a=0;a<8;++a) {
                Py_ssize_t point=8*(begin+i)+a;
                int64_t node=n.itemsize==4 ? ((const int32_t *)n.buf)[point]:((const int64_t *)n.buf)[point];
                if(node<0 || node>=nn){valid=0;break;}
                for(int j=0;j<3;++j) {
                    double value=forces[3*point+j]*motion[3*node+j];
                    products[3*a+j]=value;magnitudes[3*a+j]=fabs(value);
                }
            }
            if(!valid)break;
            /* Nonfinite products propagate to the checked absolute block sum. */
            sums[i]=sum_hex_components(products);
            absolute[i]=sum_hex_components(magnitudes);
        }
        if(!valid)break;
        reduce_work_block(sums,absolute,count);
        signed_out[block]=sums[0];absolute_out[block]=absolute[0];
        if(!isfinite(sums[0]) || !isfinite(absolute[0]))valid=0;
    }
    j->invalid=!valid;
    return NULL;
}

static PyObject *cell_work(PyObject *self, PyObject *args) {
    PyObject *force,*nodes,*increment;Py_ssize_t width;Py_buffer f={0},n={0},u={0};
    if(!PyArg_ParseTuple(args,"OOOn",&force,&nodes,&increment,&width))return NULL;
    if(PyObject_GetBuffer(force,&f,PyBUF_CONTIG_RO|PyBUF_FORMAT)<0)return NULL;
    if(PyObject_GetBuffer(nodes,&n,PyBUF_CONTIG_RO|PyBUF_FORMAT)<0){PyBuffer_Release(&f);return NULL;}
    if(PyObject_GetBuffer(increment,&u,PyBUF_CONTIG_RO|PyBUF_FORMAT)<0)goto work_error;
    if(width<1 || width>HEX_WORK_BLOCK || f.itemsize!=8 || !f.format || strcmp(f.format,"d") ||
       u.itemsize!=8 || !u.format || strcmp(u.format,"d") || u.len%24 ||
       (n.itemsize!=4 && n.itemsize!=8) || !n.format ||
       (strcmp(n.format,"i")&&strcmp(n.format,"l")&&strcmp(n.format,"q")) ||
       n.len%(8*n.itemsize) || f.len!=n.len/n.itemsize*24 ||
       (uintptr_t)f.buf%8 || (uintptr_t)u.buf%8 || (uintptr_t)n.buf%n.itemsize) {
        PyErr_SetString(PyExc_ValueError,"Invalid cell work storage");goto work_error;
    }
    Py_ssize_t cells=n.len/(8*n.itemsize),nn=u.len/24,blocks=(cells+width-1)/width;
    PyObject *signed_result=PyBytes_FromStringAndSize(NULL,blocks*8);
    PyObject *absolute_result=PyBytes_FromStringAndSize(NULL,blocks*8);
    if(!signed_result || !absolute_result){Py_XDECREF(signed_result);Py_XDECREF(absolute_result);goto work_error;}
    double *signed_out=(double *)PyBytes_AS_STRING(signed_result),*absolute_out=(double *)PyBytes_AS_STRING(absolute_result);
    WorkRange range={0,blocks,cells,width,nn,&n,f.buf,u.buf,signed_out,absolute_out,0};
    int valid=1;
#ifdef AFM_WORK_POOL
    NativePool *pool=(NativePool *)self;
    int workers=(int)(blocks<pool->count?blocks:pool->count);
    if(native_pool_acquire(pool,workers)){
        Py_DECREF(signed_result);Py_DECREF(absolute_result);goto work_error;
    }
    if(cells>=8192 && workers>1) {
        WorkRange jobs[16];
        for(int i=0;i<workers;++i) {
            jobs[i]=range;
            jobs[i].first=blocks*i/workers;
            jobs[i].stop=blocks*(i+1)/workers;
        }
        Py_BEGIN_ALLOW_THREADS
        native_pool_dispatch(pool,jobs,sizeof(WorkRange),workers,work_range);
        Py_END_ALLOW_THREADS
        for(int i=0;i<workers;++i)if(jobs[i].invalid)valid=0;
    } else
#endif
    {
        Py_BEGIN_ALLOW_THREADS
        work_range(&range);
        Py_END_ALLOW_THREADS
        valid=!range.invalid;
    }
#ifdef AFM_WORK_POOL
    pool->busy=0;
#endif
    if(!valid){Py_DECREF(signed_result);Py_DECREF(absolute_result);PyErr_SetString(PyExc_ValueError,"Invalid index or nonfinite cell work");goto work_error;}
    PyBuffer_Release(&f);PyBuffer_Release(&n);PyBuffer_Release(&u);
    return Py_BuildValue("NN",signed_result,absolute_result);
work_error:
    PyBuffer_Release(&f);PyBuffer_Release(&n);if(u.obj)PyBuffer_Release(&u);return NULL;
}

#ifdef AFM_WORK_POOL
/* Fused pointwise products only: the caller retains the original NumPy
 * summation order and one global reduction per physical mass channel. */
typedef struct {
    const double *v, *m, *other;
    double *a,*b;
    Py_ssize_t first,end;
    int valid;
} InertiaJob;

static void *inertia_products(void *raw) {
    InertiaJob *j=raw;
    int valid=1;
    for(Py_ssize_t i=j->first;i<j->end;i++) {
        double square=j->v[i]*j->v[i];
        j->a[i]=j->m[i]*square;
        valid &= isfinite(j->a[i]);
        if(j->other) {
            j->b[i]=j->other[i]*square;
            valid &= isfinite(j->b[i]);
        }
    }
    j->valid=valid;
    return NULL;
}

static PyObject *kinetic_products(NativePool *pool,PyObject *args) {
    int count=(int)PyTuple_GET_SIZE(args),workers=pool->count;
    if(pool->closed || pool->busy || pool->process!=getpid())Py_RETURN_NONE;
    if(count!=2 && count!=3) {
        PyErr_SetString(PyExc_ValueError,"Expected velocity and one or two mass diagonals");
        return NULL;
    }
    if(native_pool_acquire(pool,workers))return NULL;
    Py_buffer fields[3]={{0}};
    PyObject *result=NULL,*a=NULL,*b=NULL;
    for(int i=0;i<count;i++) {
        if(finite_view(PyTuple_GET_ITEM(args,i),fields+i)<0)goto done;
        if(fields[i].len!=fields[0].len || (uintptr_t)fields[i].buf%8) {
            PyErr_SetString(PyExc_ValueError,"Expected matching aligned kinetic fields");
            goto done;
        }
    }
    Py_ssize_t n=fields[0].len/8;
    a=PyBytes_FromStringAndSize(NULL,fields[0].len);
    if(!a)goto done;
    if(count==3 && !(b=PyBytes_FromStringAndSize(NULL,fields[0].len)))goto done;
    InertiaJob jobs[16];
    for(int i=0;i<workers;i++)jobs[i]=(InertiaJob){
        fields[0].buf,fields[1].buf,fields[2].buf,(double *)PyBytes_AS_STRING(a),
        b?(double *)PyBytes_AS_STRING(b):NULL,n*i/workers,n*(i+1)/workers,0};
    Py_BEGIN_ALLOW_THREADS
    native_pool_dispatch(pool,jobs,sizeof(InertiaJob),workers,inertia_products);
    Py_END_ALLOW_THREADS
    for(int i=0;i<workers;i++)if(!jobs[i].valid) {
        result=Py_NewRef(Py_None);
        goto done;
    }
    result=b?PyTuple_Pack(2,a,b):PyTuple_Pack(1,a);
done:
    for(int i=0;i<count;i++)if(fields[i].obj)PyBuffer_Release(&fields[i]);
    Py_XDECREF(a);Py_XDECREF(b);
    pool->busy=0;
    return result;
}
#endif
