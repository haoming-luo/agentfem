// SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
// SPDX-License-Identifier: Apache-2.0
// Standalone FP64 parity probe, not a simulation backend or a speed test.
// Host: c++ -x c++ -std=c++17 -O3 -ffp-contract=off tools/check_hex_cell.cu -o /tmp/hexcheck
// CUDA: nvcc -std=c++17 -O3 --fmad=false -Xcompiler=-ffp-contract=off tools/check_hex_cell.cu -o /tmp/hexcheck
#include <cstdio>
#include <cmath>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include "../src/agentfem/_hex_cell.h"

struct Input {
    double F[9], stress[9], displacement[24], gradient[24], modes[32];
    double velocity[24], mass[8];
};
struct Result {
    double piola[9], force[24], energy;
    double viscous[24], power, rate, pressure, bound;
    int valid, fallback;
};

#ifdef __CUDACC__
__host__ __device__
#endif
static void evaluate(const Input &in, Result &out) {
    const double volume=2., density=1., speed=4., length=.5, linear=.5, quadratic=1.;
    double c[9], det=body_geometry(in.F, c);
    out.valid = body_force(c, det, in.stress, in.displacement, in.gradient,
                           in.modes, volume, .25, out.piola, out.force, &out.energy);
    if (!out.valid) return;
    hex_bulk_cell(c, det, in.F, in.gradient, in.velocity, in.mass,
                  &volume, &density, &speed, &length, &linear, &quadratic,
                  out.viscous, &out.power, &out.rate, &out.pressure, &out.bound,
                  &out.fallback);
}

#ifdef __CUDACC__
__global__ void cells(const Input *in, Result *out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) evaluate(in[i], out[i]);
}

static bool matches(const Result &x, const Result &y) {
    if (x.valid != y.valid) return false;
    if (!x.valid) return true;  // rejected cells do not publish fields
    for (int i=0; i<9; ++i) if (x.piola[i] != y.piola[i]) return false;
    for (int i=0; i<24; ++i) if (x.force[i] != y.force[i]) return false;
    if (x.energy != y.energy || x.fallback != y.fallback) return false;
    if (x.fallback) return true;
    for (int i=0; i<24; ++i) if (x.viscous[i] != y.viscous[i]) return false;
    return x.power == y.power && x.rate == y.rate &&
           x.pressure == y.pressure && x.bound == y.bound;
}
#endif

int main() {
    constexpr int n = 259;
    Input in[n]{};
    Result ref[n]{};
    for (int i=0; i<n; ++i) {
        auto &a=in[i];
        a.F[0]=i==1 ? -1. : 1.;
        a.F[4]=a.F[8]=1.;
        a.stress[0]=3.;
        a.gradient[0]=.5;
        a.velocity[0]=-2.;
        for (double &mass: a.mass) mass=1.;
        if (i>=2) {
            a.F[1]=.01*i;
            if (i==2) a.F[8]=1.e-11;  // positive J, viscosity needs fallback
            a.stress[1]=a.stress[3]=-.1*i;
            for (int j=0; j<24; ++j) {
                a.gradient[j]=std::sin(i+j);
                a.displacement[j]=.01*std::cos(i-j);
                a.velocity[j]=.02*std::sin(i-j);
            }
            for (int j=0; j<32; ++j) a.modes[j]=std::cos(2*i+j);
        }
        evaluate(a,ref[i]);
        if (ref[i].valid != (i!=1)) return 1;
        if (ref[i].valid && ref[i].fallback != (i==2)) return 1;
    }
    if (ref[0].piola[0]!=3. || ref[0].force[0]!=3. || ref[0].energy!=0.) return 1;
    // J=1, div(v)=-1, p=-1-1/4. Force and work checked independently.
    if (ref[0].rate!=-1. || ref[0].pressure!=-1.25 || ref[0].viscous[0]!=-1.25 ||
        ref[0].power!=2.5 || ref[0].bound!=.75) return 1;
#ifdef __CUDACC__
    Input *input=nullptr;
    Result *output=nullptr;
    Result got[n]{};
    if (cudaMalloc(&input,sizeof(in))!=cudaSuccess ||
        cudaMalloc(&output,sizeof(got))!=cudaSuccess ||
        cudaMemcpy(input,in,sizeof(in),cudaMemcpyHostToDevice)!=cudaSuccess) return 2;
    cells<<<(n+127)/128,128>>>(input,output,n);
    if (cudaGetLastError()!=cudaSuccess || cudaDeviceSynchronize()!=cudaSuccess ||
        cudaMemcpy(got,output,sizeof(got),cudaMemcpyDeviceToHost)!=cudaSuccess) return 2;
    cudaFree(input);
    cudaFree(output);
    for(int i=0;i<n;++i) if(!matches(ref[i],got[i])) {
        std::fprintf(stderr,"FP64 mismatch at cell %d\n",i);
        return 3;
    }
    std::puts("CPU/CUDA parity passed");
#else
    std::puts("CPU smoke passed; CUDA not tested");
#endif
}
