/* SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
 * SPDX-License-Identifier: Apache-2.0
 * Material ABI v1: batch count, old/new F, state, properties, dt, density,
 * output stress/state/work and per-point rejection status. Trusted C only.
 * State and property lengths are supplied by the provider, never fixed here.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <math.h>
#include <float.h>
#if DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024
#error Native body arithmetic requires IEEE binary64.
#endif
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error Native body arithmetic requires strict floating point.
#endif
#include "_hex_body_native.h"
#include "_hex_affine_native.h"
#include "_hex_auxiliary.h"
#include "_native_worker_pool.h"
#include "_history_pair.h"
enum history_stage { FUSED_TILE, PREPARE_MOTION, USE_MOTION };
typedef void (*material_fn)(int,const double*,const double*,const double*,const double*,double,double,double*,double*,double*,int*);
/* Internal stretch adapter only: last two arguments are an optional previous
 * symmetric stretch and the derived stretch of the proposed configuration. */
typedef void (*stretch_fn)(int,const double*,const double*,const double*,const double*,double,double,double*,double*,double*,int*,const double*,double*);
typedef struct {
    material_fn material;
    stretch_fn stretch;
#ifdef AFM_PAIRED_HISTORY
    HistoryFunctions history;
    double *history_tile_buffer;
#endif
    const double *prior;
    double *saved;
    StateScreen bounds;
    int *admitted;
    const int64_t *repair_ids;
    int n, checked, invalid; Py_ssize_t state_width; const double *in[9]; double *out[6]; int *status; double dt,rho;
    int damped, nodal; Py_ssize_t velocity_nodes;
    enum history_stage stage;
    const double *velocity, *increment, *viscosity[6]; const int32_t *cell_nodes;
    double *viscous_out[5]; int *viscous_status;
} body_job;
typedef struct {
    pthread_mutex_t mutex;
    body_job base;
    int next, tile;
} body_queue;
typedef struct {
    body_queue *queue;
    NativeWorker *lane;
    int invalid;
} queued_body_job;
static body_job body_slice(const body_job *base,int start,int count) {
    body_job part=*base;
    const Py_ssize_t iw[9]={9,9,base->state_width,0,base->nodal?0:24,24,32,1,1};
    const Py_ssize_t ow[6]={9,base->state_width,1,9,24,1};
    part.n=count;part.invalid=0;
    part.status=base->status+start;
    if(base->admitted)part.admitted=base->admitted+start;
    if(base->prior)part.prior=base->prior+6*(Py_ssize_t)start;
    if(base->saved)part.saved=base->saved+6*(Py_ssize_t)start;
    for(int k=0;k<9;k++)part.in[k]=base->in[k]+iw[k]*start;
    for(int k=0;k<6;k++)part.out[k]=base->out[k]+ow[k]*start;
    if(base->damped) {
        part.cell_nodes=base->cell_nodes+8*(Py_ssize_t)start;
        for(int k=0;k<6;k++)part.viscosity[k]=base->viscosity[k]+(k?1:8)*(Py_ssize_t)start;
        for(int k=base->increment?1:0;k<5;k++)
            part.viscous_out[k]=base->viscous_out[k]+(k?1:24)*(Py_ssize_t)start;
        part.viscous_status=base->viscous_status+start;
    }
    return part;
}
static inline int finite_row(const double *data, Py_ssize_t row, Py_ssize_t width) {
    return finite_copy((const unsigned char *)(data+row*width),NULL,width);
}
static int checked_body_point(body_job *j,int k) {
    /* Fixed widths let the compiler combine binary64 checks into lanes.
     * The provider's history width remains dynamic. */
    if(!finite_row(j->out[0],k,9) || !finite_row(j->out[1],k,j->state_width) ||
       !isfinite(j->out[2][k]) || !finite_row(j->out[3],k,9) ||
       !finite_row(j->out[4],k,24) || !isfinite(j->out[5][k]))return 0;
    const double *s=j->out[0]+9*k;double scale=DBL_MIN;
    for(int i=0;i<9;i++)scale=fmax(scale,fabs(s[i]));
    double tol=1.e-12*scale;
    return fabs(s[1]-s[3])<=tol && fabs(s[2]-s[6])<=tol &&
           fabs(s[5]-s[7])<=tol && j->out[5][k]>=0.;
}
/* Work on one Hex8 in worker-local storage. Check each index before either
 * read, including the post-repair pass. Nothing here owns accepted fields. */
static inline int gather_hex(const int32_t *indices, Py_ssize_t count,
                             const double *x, double *local,
                             const double *y, double *other) {
    for(int a=0;a<8;a++) {
        Py_ssize_t node=indices[a];
        if(node<0 || node>=count)return 0;
        memcpy(local+3*a,x+3*node,3*sizeof(double));
        if(y)memcpy(other+3*a,y+3*node,3*sizeof(double));
    }
    return 1;
}

/* Contract damping alone with the actual increment, not dt times the rate. */
static inline int combine_damping(body_job *j,int k,const double *damping) {
    double motion[24];
    double *force=j->out[4]+24*(Py_ssize_t)k;
    const int32_t *nodes=j->cell_nodes+8*(Py_ssize_t)k;
    if(!gather_hex(nodes,j->velocity_nodes,j->increment,motion,NULL,NULL))return 0;
    hex_add_damping(motion,damping,force,j->viscous_out[2]+k,j->viscous_out[3]+k);
    return finite_row(force,0,24) && isfinite(j->viscous_out[3][k]);
}

/* Static groups start on work-block boundaries even with dynamic material
 * tiles. No group crosses a worker boundary or shortens the summation tree. */
static void *damping_blocks(void *raw) {
    body_job *j=raw;
    double *signed_work=j->viscous_out[2], *absolute=j->viscous_out[3];
    for(Py_ssize_t k=0;k<j->n;k+=HEX_WORK_BLOCK) {
        reduce_work_block(signed_work+k,absolute+k,j->n-k<HEX_WORK_BLOCK?j->n-k:HEX_WORK_BLOCK);
        if(!isfinite(signed_work[k]) || !isfinite(absolute[k]))j->invalid=1;
    }
    return NULL;
}

/* One conditioning rejection sends the whole viscosity batch to its reference
 * evaluator. Restore the pure force from checked stresses, never by subtracting
 * rounded forces or calling a stateful material a second time. */
static int finish_damping(body_job *j,int workers,NativePool *pool) {
    int rejected=0;
    for(int k=0;k<j->n;k++)rejected|=j->viscous_status[k];
    if(rejected) {
        for(Py_ssize_t k=0;k<j->n;k++) {
            double u[24];
            if(!gather_hex(j->cell_nodes+8*k,j->velocity_nodes,j->in[4],u,NULL,NULL) ||
               !body_cell(j->in[1]+9*k,j->out[0]+9*k,u,j->in[5]+24*k,j->in[6]+32*k,
                    j->in[7][k],j->in[8][k],j->out[3]+9*k,j->out[4]+24*k,j->out[5]+k) ||
               !checked_body_point(j,(int)k))return 0;
        }
        return 1;
    }
    if(!pool || workers==1 || j->n<8192) {
        damping_blocks(j);
        return !j->invalid;
    }
    Py_ssize_t blocks=1+(j->n-1)/HEX_WORK_BLOCK;
    if(workers>blocks)workers=(int)blocks;
    body_job slices[16];
    for(int i=0;i<workers;i++) {
        int first=(int)((blocks*i/workers)*HEX_WORK_BLOCK);
        int end=i==workers-1?j->n:(int)((blocks*(i+1)/workers)*HEX_WORK_BLOCK);
        slices[i]=body_slice(j,first,end-first);
    }
    native_pool_dispatch(pool,slices,sizeof(body_job),workers,damping_blocks);
    for(int i=0;i<workers;i++)if(slices[i].invalid)return 0;
    return 1;
}

static void *execute_body(void *raw) {
    body_job *j=raw;
    if(!j->repair_ids && !j->saved) {
        /* The private stretch adapter already fills its complete output with
         * sentinels before calling the law. Public providers still need them. */
        const Py_ssize_t widths[3]={9,j->state_width,1};
        for(int h=0;h<3;h++)for(Py_ssize_t k=0;k<j->n*widths[h];k++)j->out[h][k]=NAN;
    }
    if(!j->repair_ids) {
#ifdef AFM_PAIRED_HISTORY
        if(j->stage==PREPARE_MOTION) {
            /* Borrow 16 of 24 doubles per cell from unpublished force storage.
             * The next pass consumes this entire tile before writing forces. */
            double *tile=j->out[4];
            history_motion(j->history,j->n,j->in[0],j->in[1],j->rho,j->status,
                           j->prior,j->saved,tile,tile+6*j->n,tile+15*j->n);
            return NULL;
        }
        if(j->history.update)
            history_tile(j->history,j->n,(int)j->state_width-6,j->history_tile_buffer,
                         j->in[0],j->in[1],j->in[2],j->in[3],j->dt,j->rho,
                         j->out[0],j->out[1],j->out[2],j->status,j->prior,j->saved,
                         j->stage==USE_MOTION?j->out[4]:NULL);
        else
#endif
        if(j->stretch)
            j->stretch(j->n,j->in[0],j->in[1],j->in[2],j->in[3],j->dt,j->rho,
                       j->out[0],j->out[1],j->out[2],j->status,j->prior,j->saved);
        else
            j->material(j->n,j->in[0],j->in[1],j->in[2],j->in[3],j->dt,j->rho,
                        j->out[0],j->out[1],j->out[2],j->status);
    }
    /* A paired tile has just written contiguous history. Its rejected rows
     * are provisional; replace their decisions after the reference repair. */
    if(j->bounds && !j->repair_ids)j->bounds(j->n,j->out[1],j->admitted);
    for(int row=0;row<j->n;row++) {
        int k=j->repair_ids?(int)j->repair_ids[row]:row;
        if(!j->repair_ids && j->status[k])continue;
        if(j->bounds && j->repair_ids)
            j->bounds(1,j->out[1]+k*j->state_width,j->admitted+k);
        double velocity[24],local[24];
        if(j->damped && !gather_hex(j->cell_nodes+8*(Py_ssize_t)k,j->velocity_nodes,
                   j->velocity,velocity,j->nodal?j->in[4]:NULL,local)) {
            j->invalid=1;continue;
        }
        const double *u=j->nodal?local:j->in[4]+24*(Py_ssize_t)k;
        double cofactor[9],det=body_geometry(j->in[1]+9*k,cofactor);
        if(!body_force(cofactor,det,j->out[0]+9*k,u,j->in[5]+24*k,
              j->in[6]+32*k,j->in[7][k],j->in[8][k],j->out[3]+9*k,
              j->out[4]+24*k,j->out[5]+k)) {
            /* Invalid geometry is never presented as a material repair. */
            for(int h=0;h<9;h++)j->out[3][9*k+h]=NAN;
            for(int h=0;h<24;h++)j->out[4][24*k+h]=NAN;
            j->out[5][k]=NAN;
        }
        /* Exactly the material/body constructor checks, while the cell is
         * local to its worker. Rejected material points are checked only
         * after exact repair. Publication still waits for every worker. */
        if(j->checked && !checked_body_point(j,k))j->invalid=1;
        if(j->damped) {
            /* Same cell formula and summation order as the separate pass.
             * Nodal gather is local scratch, never a full n*8*3 array. */
            double local_damping[24];
            double *damping=j->increment?local_damping:j->viscous_out[0]+24*(Py_ssize_t)k;
            hex_bulk_cell(cofactor,det,j->in[1]+9*k,j->in[5]+24*k,velocity,j->viscosity[0]+8*k,
                j->in[7]+k,j->viscosity[1]+k,j->viscosity[2]+k,j->viscosity[3]+k,
                j->viscosity[4]+k,j->viscosity[5]+k,damping,
                j->viscous_out[1]+k,j->viscous_out[2]+k,j->viscous_out[3]+k,
                j->viscous_out[4]+k,j->viscous_status+k);
            if(j->viscous_status[k]) {
                for(int a=0;a<24;a++)damping[a]=NAN;
                for(int a=1;a<5;a++)j->viscous_out[a][k]=NAN;
            } else if(j->checked) {
                /* For compact output, both the pure and summed forces are
                 * checked: nonfinite damping cannot give a finite sum. */
                if(!j->increment && !finite_row(damping,0,24))j->invalid=1;
                for(int a=1;a<5;a++)if(!isfinite(j->viscous_out[a][k]))j->invalid=1;
                if(j->viscous_out[1][k]<0. || j->viscous_out[4][k]<0.)j->invalid=1;
                if(j->increment && !combine_damping(j,k,damping))j->invalid=1;
            }
        }
    }
    return NULL;
}
static int execute_jobs(body_job *jobs,int workers,NativePool *pool) {
    /* Called without the GIL. A single worker needs no temporary OS thread;
     * repair needs workers only for slices containing rejected points. */
    if(workers==1) { execute_body(&jobs[0]); return 0; }
    if(pool) {
        native_pool_dispatch(pool,jobs,sizeof(body_job),workers,execute_body);
        return 0;
    }
    pthread_t threads[16]; int started=0,failed=0;
    for(int i=0;i<workers;i++) {
        if(!jobs[i].n)continue;
        if(pthread_create(&threads[started],NULL,execute_body,&jobs[i])) {failed=1;break;}
        started++;
    }
    for(int i=0;i<started;i++) pthread_join(threads[i],NULL);
    return failed;
}
static void *execute_queued_body(void *raw) {
    queued_body_job *worker=raw;body_queue *q=worker->queue;
#ifdef AFM_PAIRED_HISTORY
    double *scratch=NULL;
    if(q->base.history.update && q->base.stage!=PREPARE_MOTION) {
        /* 6 strain + 12 stress + 9 frame + 4 scalars + old/new history. */
        size_t width=31+2*(q->base.state_width-6);
        /* The paired ABI bounds width and tile to 159 and 1024.
         * The pool lease lasts through joining all workers and repair. */
        NativeWorker *lane=worker->lane;
        size_t count=width*q->tile;
        if(lane && lane->history_capacity>=count) scratch=lane->history_scratch;
        else {
            scratch=malloc(sizeof(double)*count);
            if(!scratch) {worker->invalid=2;return NULL;}
            if(lane) {
                free(lane->history_scratch);
                lane->history_scratch=scratch;
                lane->history_capacity=count;
            }
        }
    }
#endif
    for(;;) {
        pthread_mutex_lock(&q->mutex);
        int start=q->next,remaining=q->base.n-start;
        int count=remaining<q->tile?remaining:q->tile;
        q->next+=count;
        pthread_mutex_unlock(&q->mutex);
        if(!count)break;
        body_job part=body_slice(&q->base,start,count);
#ifdef AFM_PAIRED_HISTORY
        part.history_tile_buffer=scratch;
#endif
        execute_body(&part);
        worker->invalid|=part.invalid;
    }
#ifdef AFM_PAIRED_HISTORY
    if(!worker->lane)free(scratch);
#endif
    return NULL;
}
/* Only an internal paired-history call may submit its independent
 * reference calculation here. It enters with the GIL and cannot return
 * or propagate an exception before all tile readers and writers join. */
static int execute_tiled(body_job *base,int workers,int tile,NativePool *pool,int *invalid,
                         PyObject *callback,PyObject *ids,PyObject **replacement) {
    body_queue queue;queue.base=*base;queue.next=0;queue.tile=tile;
    if(pthread_mutex_init(&queue.mutex,NULL))return 1;
    queued_body_job jobs[16];
    for(int i=0;i<workers;i++){
        jobs[i].queue=&queue;
        jobs[i].lane=pool?pool->arguments+i:NULL;
        jobs[i].invalid=0;
    }
    int failed=0,started=0;pthread_t threads[16];
    if(callback) {
        native_pool_start(pool,jobs,sizeof(queued_body_job),workers,execute_queued_body);
        *replacement=PyObject_CallOneArg(callback,ids);
        Py_BEGIN_ALLOW_THREADS
        native_pool_join(pool);
        Py_END_ALLOW_THREADS
    }
    else if(workers==1)execute_queued_body(&jobs[0]);
    else if(pool)native_pool_dispatch(pool,jobs,sizeof(queued_body_job),workers,execute_queued_body);
    else {
        for(int i=0;i<workers;i++) {
            if(pthread_create(&threads[i],NULL,execute_queued_body,&jobs[i])){failed=1;break;}
            started++;
        }
        for(int i=0;i<started;i++)pthread_join(threads[i],NULL);
    }
    for(int i=0;i<workers;i++)*invalid|=jobs[i].invalid;
    pthread_mutex_destroy(&queue.mutex);
    return failed;
}
enum body_mode { CELL_INPUT, NODAL_INPUT, STRETCH_INPUT, PAIRED_HISTORY, STAGED_HISTORY };
static PyObject *run_impl(PyObject *self,PyObject *args,int checked,enum body_mode mode) {
    int staged=mode==STAGED_HISTORY;
    if(staged)mode=PAIRED_HISTORY;
    int nodal=mode==NODAL_INPUT;
    unsigned long long ma; Py_ssize_t state_width,property_count; PyObject *inputs,*callback;
    Py_buffer buffers[9]={{0}}, viscous_buffers[8]={{0}}, increment={0};
    PyObject *out[6]={NULL}, *viscous_out[6]={NULL}; PyObject *result=NULL;
    int workers,*status=NULL,acquired=0,tile=0; double dt,rho;
    PyObject *executor=Py_None, *viscous=Py_None;NativePool *pool=NULL;
    PyObject *prior=NULL,*saved=NULL;
    unsigned long long bounds_address=0;
#ifdef AFM_PAIRED_HISTORY
    unsigned long long history_address=0;
    if(mode==PAIRED_HISTORY) {
        if(!PyArg_ParseTuple(args,"KOddinnOOiOOK|K",&ma,&inputs,&dt,&rho,&workers,&state_width,
                &property_count,&callback,&executor,&tile,&viscous,&prior,&history_address,
                &bounds_address))return NULL;
        if(!history_address || tile<2 || tile>1024 || state_width<7 || state_width>70) {
            PyErr_SetString(PyExc_ValueError,"Invalid paired history kernel or tile size");return NULL;
        }
    } else
#endif
    if(mode==STRETCH_INPUT) {
        if(!PyArg_ParseTuple(args,"KOddinnOOiOO",&ma,&inputs,&dt,&rho,&workers,&state_width,&property_count,&callback,&executor,&tile,&viscous,&prior)) return NULL;
    } else if(!PyArg_ParseTuple(args,"KOddinnO|OiO",&ma,&inputs,&dt,&rho,&workers,&state_width,&property_count,&callback,&executor,&tile,&viscous)) return NULL;
    if(!PyCallable_Check(callback)||!ma||state_width<1||property_count<0||!PyTuple_Check(inputs)||PyTuple_GET_SIZE(inputs)!=9||workers<1||workers>16||tile<0||!isfinite(dt)||dt<=0||!isfinite(rho)||rho<=0) {
        PyErr_SetString(PyExc_ValueError,"Invalid native material/body configuration"); return NULL;
    }
    if(executor!=Py_None) {
        if(Py_TYPE(executor)!=&NativePoolType) {
            PyErr_SetString(PyExc_TypeError,"Expected an instance native executor");return NULL;
        }
        pool=(NativePool *)executor;
        if(native_pool_acquire(pool,workers))return NULL;
        acquired=1;
    }
    for(int i=0;i<9;i++) {
        if(PyObject_GetBuffer(PyTuple_GET_ITEM(inputs,i),&buffers[i],PyBUF_C_CONTIGUOUS|PyBUF_FORMAT)) goto cleanup;
        if(buffers[i].itemsize!=8||!buffers[i].format||strcmp(buffers[i].format,"d")||(uintptr_t)buffers[i].buf%8) {
            PyErr_SetString(PyExc_ValueError,"Native double body buffers required"); goto cleanup;
        }
    }
    Py_ssize_t n=buffers[0].len/72;
    if(n<1||n>INT_MAX||n>PY_SSIZE_T_MAX/256||state_width>PY_SSIZE_T_MAX/8/n||property_count>PY_SSIZE_T_MAX/8) { PyErr_SetString(PyExc_ValueError,"Invalid body count"); goto cleanup; }
    if(prior) {
        nodal=viscous!=Py_None && buffers[4].ndim==2;
        if(prior!=Py_None && (!PyBytes_CheckExact(prior) || PyBytes_GET_SIZE(prior)!=n*48 ||
                              (uintptr_t)PyBytes_AS_STRING(prior)%sizeof(double))) {
            PyErr_SetString(PyExc_ValueError,"Invalid prior stretch buffer"); goto cleanup;
        }
        saved=PyBytes_FromStringAndSize(NULL,n*48);
        if(!saved)goto cleanup;
    }
    const Py_ssize_t iw[9]={9,9,state_width,0,nodal?0:24,24,32,1,1},ow[6]={9,state_width,1,9,24,1};
    if(nodal && (viscous==Py_None || buffers[4].ndim!=2 || buffers[4].shape[1]!=3)) {
        PyErr_SetString(PyExc_ValueError,"Nodal displacement requires a damped Hex8 batch");goto cleanup;
    }
    for(int i=0;i<9;i++) if(!(nodal && i==4) && buffers[i].len!=(i==3 ? property_count : n*iw[i])*8) {
        PyErr_SetString(PyExc_ValueError,"Incompatible fused body lengths"); goto cleanup;
    }
    for(int i=0;i<6;i++) {
        out[i]=PyBytes_FromStringAndSize(NULL,n*ow[i]*8);
        if(!out[i]) goto cleanup;
    }
    if(viscous!=Py_None) {
        int combined=checked && nodal && PyTuple_Check(viscous) && PyTuple_GET_SIZE(viscous)==9;
        if(!PyTuple_Check(viscous)||(!combined && PyTuple_GET_SIZE(viscous)!=8)) {
            PyErr_SetString(PyExc_ValueError,"Damped body requires velocity, connectivity, mass and five coefficients");goto cleanup;
        }
        for(int i=0;i<8;i++) {
            if(PyObject_GetBuffer(PyTuple_GET_ITEM(viscous,i),&viscous_buffers[i],PyBUF_C_CONTIGUOUS|PyBUF_FORMAT))goto cleanup;
            Py_buffer *v=viscous_buffers+i;int bytes=i==1?4:8;
            if(v->itemsize!=bytes||!v->format||strcmp(v->format,i==1?"i":"d")||(uintptr_t)v->buf%bytes) {
                PyErr_SetString(PyExc_ValueError,"Damped body requires aligned float64/int32 buffers");goto cleanup;
            }
            if((i==0 && (v->ndim!=2||v->shape[1]!=3)) ||
               (i>0 && v->len!=n*(i<3?8:1)*bytes)) {
                PyErr_SetString(PyExc_ValueError,"Damped body buffer layout differs");goto cleanup;
            }
        }
        if(nodal && buffers[4].len!=viscous_buffers[0].len) {
            PyErr_SetString(PyExc_ValueError,"Nodal velocity and displacement layouts differ");goto cleanup;
        }
        if(combined) {
            if(finite_view(PyTuple_GET_ITEM(viscous,8),&increment)<0)goto cleanup;
            if(increment.len!=buffers[4].len || increment.ndim!=2 || increment.shape[1]!=3 ||
               !increment.buf || !increment.readonly || (uintptr_t)increment.buf%8) {
                PyErr_SetString(PyExc_ValueError,"Expected immutable nodal increment matching velocity");goto cleanup;
            }
        }
        for(int i=0;i<6;i++) {
            if(combined && i==0) {
                viscous_out[i]=Py_NewRef(Py_None);
                continue;
            }
            viscous_out[i]=PyBytes_FromStringAndSize(NULL,n*(i==5?sizeof(int):(i?1:24)*sizeof(double)));
            if(!viscous_out[i])goto cleanup;
        }
    }
    status=PyMem_Calloc((size_t)n,bounds_address?2*sizeof(int):sizeof(int));
    if(!status) { PyErr_NoMemory(); goto cleanup; }
    if(workers>n) workers=(int)n;
    body_job jobs[16]={{0}}; int failed=0,tiled_invalid=0;
    for(int i=0;i<workers;i++) {
        Py_ssize_t start=n*i/workers,end=n*(i+1)/workers;
        jobs[i].checked=checked; jobs[i].invalid=0;
        jobs[i].state_width=state_width;
        if(saved) {
#ifdef AFM_PAIRED_HISTORY
            if(mode==PAIRED_HISTORY) {
                jobs[i].history=(HistoryFunctions){(polar_increment_fn)(uintptr_t)ma,
                                                    (history_update_fn)(uintptr_t)history_address};
            } else
#endif
            jobs[i].stretch=(stretch_fn)(uintptr_t)ma;
            jobs[i].saved=(double*)PyBytes_AS_STRING(saved)+6*start;
            if(prior!=Py_None)jobs[i].prior=(const double*)PyBytes_AS_STRING(prior)+6*start;
        } else jobs[i].material=(material_fn)(uintptr_t)ma;
        jobs[i].n=(int)(end-start); jobs[i].dt=dt; jobs[i].rho=rho;
        jobs[i].status=status+start;
        if(bounds_address) {
            jobs[i].bounds=(StateScreen)(uintptr_t)bounds_address;
            jobs[i].admitted=status+n+start;
        }
        for(int k=0;k<9;k++) jobs[i].in[k]=(const double*)buffers[k].buf+iw[k]*start;
        for(int k=0;k<6;k++) jobs[i].out[k]=(double*)PyBytes_AS_STRING(out[k])+ow[k]*start;
        if(viscous!=Py_None) {
            jobs[i].damped=1;jobs[i].nodal=nodal;jobs[i].velocity=viscous_buffers[0].buf;
            jobs[i].velocity_nodes=viscous_buffers[0].shape[0];
            jobs[i].cell_nodes=(const int32_t*)viscous_buffers[1].buf+8*start;
            for(int k=0;k<6;k++)jobs[i].viscosity[k]=(const double*)viscous_buffers[k+2].buf+(k?1:8)*start;
            jobs[i].increment=increment.buf;
            for(int k=increment.obj?1:0;k<5;k++)
                jobs[i].viscous_out[k]=(double*)PyBytes_AS_STRING(viscous_out[k])+(k?1:24)*start;
            jobs[i].viscous_status=(int*)PyBytes_AS_STRING(viscous_out[5])+start;
        }
    }
    body_job base=jobs[0];base.n=(int)n;
    staged=staged && pool && workers>1;
    if(staged) {
        for(int i=0;i<9;i++)staged &= buffers[i].readonly;
        if(viscous!=Py_None)
            for(int i=0;i<8;i++)staged &= viscous_buffers[i].readonly;
    }
    if(staged)base.stage=PREPARE_MOTION;
    Py_BEGIN_ALLOW_THREADS
    failed=tile?execute_tiled(&base,workers,tile,pool,&tiled_invalid,NULL,NULL,NULL):execute_jobs(jobs,workers,pool);
    Py_END_ALLOW_THREADS
    if(PyErr_CheckSignals()) goto cleanup;
    if(tiled_invalid&2) {PyErr_NoMemory();goto cleanup;}
    if(failed) { PyErr_SetString(PyExc_RuntimeError,"Native body thread creation failed"); goto cleanup; }
    /* For staged execution the status array is complete after motion.
     * Both passes use exactly the same tile boundaries and point order. */
    if(staged)base.stage=USE_MOTION;
    Py_ssize_t bad=0;
    for(Py_ssize_t i=0;i<n;i++) if(status[i]) bad++;
    if(bad) {
        PyObject *indices=PyBytes_FromStringAndSize(NULL,bad*sizeof(int64_t));
        if(!indices) goto cleanup;
        int64_t *ids=(int64_t*)PyBytes_AS_STRING(indices);
        Py_ssize_t k=0;
        for(Py_ssize_t i=0;i<n;i++) if(status[i]) ids[k++]=i;
        PyObject *replacement=NULL;
        if(staged) {
            failed=execute_tiled(&base,workers,tile,pool,&tiled_invalid,callback,indices,&replacement);
            if(failed || (tiled_invalid&2)) {
                Py_XDECREF(replacement);Py_DECREF(indices);
                if(failed)PyErr_SetString(PyExc_RuntimeError,"Native body queue failed");
                else if(!PyErr_Occurred())PyErr_NoMemory();
                goto cleanup;
            }
        } else replacement=PyObject_CallOneArg(callback,indices);
        if(!replacement) { Py_DECREF(indices); goto cleanup; }
        Py_buffer fixed[3]={{0}}; int valid=1;
        if(!PyTuple_Check(replacement)||PyTuple_GET_SIZE(replacement)!=3) {
            PyErr_SetString(PyExc_ValueError,"Fallback must return three buffers"); valid=0;
        }
        for(int j=0;j<3 && valid;j++) {
            if(PyObject_GetBuffer(PyTuple_GET_ITEM(replacement,j),&fixed[j],PyBUF_C_CONTIGUOUS|PyBUF_FORMAT)) {valid=0;break;}
            if(fixed[j].itemsize!=8||!fixed[j].format||strcmp(fixed[j].format,"d")||(uintptr_t)fixed[j].buf%8||fixed[j].len!=bad*ow[j]*8) {
                PyErr_SetString(PyExc_ValueError,"Invalid fallback buffer");valid=0;break;
            }
            const double *v=fixed[j].buf;
            for(Py_ssize_t i=0;i<bad*ow[j];i++) if(!isfinite(v[i])) {
                PyErr_SetString(PyExc_ValueError,"Nonfinite fallback output");valid=0;break;
            }
        }
        if(valid) for(int j=0;j<3;j++) for(Py_ssize_t i=0;i<bad;i++)
            memcpy(PyBytes_AS_STRING(out[j])+ids[i]*ow[j]*8,(const char*)fixed[j].buf+i*ow[j]*8,ow[j]*8);
        for(int j=0;j<3;j++) if(fixed[j].obj) PyBuffer_Release(&fixed[j]);
        Py_DECREF(replacement);
        if(!valid) {Py_DECREF(indices);goto cleanup;}
        /* Reuse the ordered global row IDs already checked by the callback.
         * Split the rejected points, not the mesh. Preserve any error from
         * the first pass, even in a worker that has no repairs to perform. */
        for(int j=0;j<workers;j++) {
            Py_ssize_t start=bad*j/workers;
            int invalid=jobs[j].invalid;
            jobs[j]=base;
            jobs[j].invalid=invalid;
            jobs[j].repair_ids=ids+start;
            jobs[j].n=(int)(bad*(j+1)/workers-start);
        }
        Py_BEGIN_ALLOW_THREADS
        failed=execute_jobs(jobs,workers,pool);
        Py_END_ALLOW_THREADS
        Py_DECREF(indices);
        if(PyErr_CheckSignals()) goto cleanup;
        if(failed) {PyErr_SetString(PyExc_RuntimeError,"Native repair thread creation failed");goto cleanup;}
    } else if(staged) {
        Py_BEGIN_ALLOW_THREADS
        failed=execute_tiled(&base,workers,tile,pool,&tiled_invalid,NULL,NULL,NULL);
        Py_END_ALLOW_THREADS
        if(PyErr_CheckSignals())goto cleanup;
        if(tiled_invalid&2) {PyErr_NoMemory();goto cleanup;}
        if(failed) {PyErr_SetString(PyExc_RuntimeError,"Native body queue failed");goto cleanup;}
    }
    for(int j=0;j<workers;j++)if(jobs[j].invalid||tiled_invalid) {
        PyErr_SetString(PyExc_ValueError,"Nonfinite or inadmissible native material/body output");goto cleanup;
    }
    if(bounds_address) {
        for(Py_ssize_t i=0;i<n;i++) if(status[n+i]!=1) {
            PyErr_Format(PyExc_ValueError,
                "AFM-HISTORY-STATE: history outside declared domain at batch point %zd",i);
            goto cleanup;
        }
    }
    /* The Python material/body constructors validate all immutable buffers
     * before they can enter a trial. Avoid an identical full-array scan here. */
    if(increment.obj) {
        int valid;
        Py_BEGIN_ALLOW_THREADS
        valid=finish_damping(&base,workers,pool);
        Py_END_ALLOW_THREADS
        if(!valid) {PyErr_SetString(PyExc_ValueError,"Invalid damped force or cell work");goto cleanup;}
    }
    int fields=viscous==Py_None?6:12;
    result=PyTuple_New(fields+(saved!=NULL));
    if(result && saved)PyTuple_SET_ITEM(result,fields,Py_NewRef(saved));
    if(result) for(int i=0;i<6;i++) {
        PyTuple_SET_ITEM(result,i,Py_NewRef(out[i]));
        if(viscous!=Py_None)PyTuple_SET_ITEM(result,i+6,Py_NewRef(viscous_out[i]));
    }
cleanup:
    Py_XDECREF(saved);
    if(increment.obj)PyBuffer_Release(&increment);
    if(acquired)pool->busy=0;
    PyMem_Free(status);
    for(int i=0;i<6;i++) Py_XDECREF(out[i]);
    for(int i=0;i<6;i++) Py_XDECREF(viscous_out[i]);
    for(int i=0;i<9;i++) if(buffers[i].obj) PyBuffer_Release(&buffers[i]);
    for(int i=0;i<8;i++) if(viscous_buffers[i].obj) PyBuffer_Release(&viscous_buffers[i]);
    return result;
}
static PyObject *run(PyObject *self,PyObject *args) {return run_impl(self,args,0,CELL_INPUT);}
static PyObject *run_checked(PyObject *self,PyObject *args) {return run_impl(self,args,1,CELL_INPUT);}
static PyObject *run_nodal(PyObject *self,PyObject *args) {return run_impl(self,args,1,NODAL_INPUT);}
static PyObject *run_stretch(PyObject *self,PyObject *args) {return run_impl(self,args,1,STRETCH_INPUT);}
#ifdef AFM_PAIRED_HISTORY
static PyObject *run_paired_history(PyObject *self,PyObject *args) {return run_impl(self,args,1,PAIRED_HISTORY);}
static PyObject *run_staged_history(PyObject *self,PyObject *args) {return run_impl(self,args,1,STAGED_HISTORY);}
#endif
#include "_hex_auxiliary_dispatch.h"
static PyMethodDef methods[]={
#ifdef AFM_PAIRED_HISTORY
    {"_run_paired_history_checked",run_paired_history,METH_VARARGS,"Private tiled strain-history adapter"},
    {"_run_staged_history_checked",run_staged_history,METH_VARARGS,"Overlap exact repair with independent history tiles"},
#endif
    {"_run_stretch_checked",run_stretch,METH_VARARGS,"Private derived-stretch material adapter"},
    {"create_pool",native_pool_create,METH_O,"Create an instance-owned sleeping native executor"},
    {"run",run,METH_VARARGS,"Trusted C material ABI with core-owned immutable body output"},
    {"run_checked",run_checked,METH_VARARGS,"Worker-validated immutable material and body output"},
    {"run_tiled_checked",run_checked,METH_VARARGS,"Opt-in dynamically tiled, worker-validated body execution"},
    {"run_damped_checked",run_checked,METH_VARARGS,"Joined material, body and locally gathered bulk-viscosity response"},
    {"run_nodal_damped_checked",run_nodal,METH_VARARGS,"Gather displacement and velocity at the point of use"},
    {"auxiliary",auxiliary,METH_VARARGS,"Joined disjoint-cell arithmetic with immutable output"},
    {NULL,NULL,0,NULL}};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,"_body_pipeline",NULL,-1,methods};
PyMODINIT_FUNC PyInit__body_pipeline(void) {
    if(PyType_Ready(&NativePoolType)<0)return NULL;
    PyObject *m=PyModule_Create(&module);
    if(m && (PyModule_AddType(m,&NativePoolType)<0 ||
             PyModule_AddIntConstant(m,"_TILED_STATE_BOUNDS",1)<0 ||
             PyModule_AddIntConstant(m,"_DAMPED_WORK_BLOCK",HEX_WORK_BLOCK)<0 ||
             PyModule_AddIntConstant(m,"_GRADIENT_WITH_MARGIN",GRADIENT_WITH_MARGIN)<0 ||
             PyModule_AddIntConstant(m,"_GRADIENT_WITH_J",GRADIENT_WITH_J)<0)) {
        Py_DECREF(m);return NULL;
    }
    return m;
}
