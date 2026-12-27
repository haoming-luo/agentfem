// SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
// SPDX-License-Identifier: Apache-2.0
// Developer-only FP64 replay of an admitted Hex8 frame. The Python runner
// owns and validates each contiguous buffer and the device stream.
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define LOCAL __device__
#else
#define LOCAL
#endif
#include "../src/agentfem/_hex_cell.h"
#define AFM_SCALAR_HISTORY
#include "../src/agentfem/_history_motion.h"

struct Frame {
    const int32_t *nodes, *starts, *entries;
    const double *u, *v, *du, *g, *h, *volume, *hg, *mass;
    const double *rho, *speed, *length, *linear, *quadratic, *stress, *old;
    double *F, *P, *force, *energy, *power, *bound, *work, *absolute, *strain, *rotation, *rejected, *nodal;
};

// Predict the right-stretch path. No material response is accepted here.
// Rows sent to the spectral reference remain explicitly masked.
static LOCAL void motion(Frame a, int64_t k) {
    PairMatrix previous, current, v, r, unused;
    for (int i=0; i<9; ++i) {
        previous.a[i] = a.old[9*k+i];
        current.a[i] = a.F[9*k+i];
    }
    Mask ok = 1;
    PairMatrix u = pair_polar(previous,&unused,&ok);
    PairMatrix strain = history_stretch_increment(u,current,&v,&r,&ok);
    a.rejected[k] = ok ? 0. : 1.;
    for (int i=0; i<9; ++i) {
        a.strain[9*k+i] = ok ? strain.a[i] : 0.;
        a.rotation[9*k+i] = ok ? r.a[i] : 0.;
    }
}

static LOCAL void evaluate(Frame a, int64_t k) {
    double u[24], v[24], du[24], c[9], viscous[24], rate, pressure;
    for (int i=0; i<8; ++i) {
        int64_t node = a.nodes[8*k+i];
        for (int d=0; d<3; ++d) {
            u[3*i+d] = a.u[3*node+d];
            v[3*i+d] = a.v[3*node+d];
            du[3*i+d] = a.du[3*node+d];
        }
    }
    double *f = a.F+9*k, *force = a.force+24*k;
    const double *g = a.g+24*k;
    hex_mean_gradient(u,g,f);
    double det = body_geometry(f,c);
    int status = 1;
    if (body_force(c,det,a.stress+9*k,u,g,a.h+32*k,a.volume[k],a.hg[k],
                   a.P+9*k,force,a.energy+k)) {
        hex_bulk_cell(c,det,f,g,v,a.mass+8*k,a.volume+k,a.rho+k,a.speed+k,
                      a.length+k,a.linear+k,a.quadratic+k,viscous,a.power+k,
                      &rate,&pressure,a.bound+k,&status);
    }
    if (status) {
        // This replay does not implement the solver's exact fallback.
        // Reject the frame rather than timing an incomplete contribution.
        for (int i=0; i<24; ++i) force[i] = NAN;
        return;
    }
    hex_add_damping(du,viscous,force,a.work+k,a.absolute+k);
}

static LOCAL void gather(Frame a, int64_t node, int n) {
    if (!hex_node_force(a.entries,a.starts[node],a.starts[node+1],
                        8LL*n,a.force,nullptr,a.nodal+3*node))
        a.nodal[3*node] = NAN;
}

#ifdef __CUDACC__
__global__ void cells(Frame a, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i<n) evaluate(a,i);
}
__global__ void increments(Frame a, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i<n) motion(a,i);
}
__global__ void nodes(Frame a, int n, int nn) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i<nn) gather(a,i,n);
}
#endif

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT int replay(Frame *a, int n, int nn, void *stream) {
#ifdef __CUDACC__
    auto queue = reinterpret_cast<cudaStream_t>(stream);
    cells<<<(n+127)/128,128,0,queue>>>(*a,n);
    cudaError_t rc = cudaGetLastError();
    if (rc != cudaSuccess) return int(rc);
    increments<<<(n+127)/128,128,0,queue>>>(*a,n);
    rc = cudaGetLastError();
    if (rc != cudaSuccess) return int(rc);
    nodes<<<(nn+127)/128,128,0,queue>>>(*a,n,nn);
    return int(cudaGetLastError());
#else
    (void)stream;
    for (int i=0; i<n; ++i) evaluate(*a,i);
    for (int i=0; i<n; ++i) motion(*a,i);
    for (int i=0; i<nn; ++i) gather(*a,i,n);
    return 0;
#endif
}
