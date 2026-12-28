// SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "_q4_run.h"
#include <memory>
#include <limits>
#include <cstring>
#include <type_traits>

namespace afm_q4 {
constexpr const char* name="agentfem.director_q4.v5";
struct Input {
    Py_buffer b{};
    Input(PyObject* obj, int width) {
        if (PyObject_GetBuffer(obj,&b,PyBUF_FORMAT|PyBUF_C_CONTIGUOUS)<0)
            throw std::invalid_argument("Missing Q4 array.");
        if (!b.format || std::strcmp(b.format,"d") || !b.len || b.len%(8*width) ||
            reinterpret_cast<uintptr_t>(b.buf)%alignof(double) || b.len/8>INT_MAX) {
            PyBuffer_Release(&b);
            throw std::invalid_argument("Expected nonempty, aligned, contiguous Q4 doubles.");
        }
        for (int i=0;i<size();++i)
            if (!std::isfinite(data()[i])) {
                PyBuffer_Release(&b);
                throw std::invalid_argument("Nonfinite Q4 data.");
            }
    }
    ~Input() { PyBuffer_Release(&b); }
    int size() const { return int(b.len/8); }
    const double* data() const { return static_cast<const double*>(b.buf); }
};
inline int integer(double x,int bound) {
    if (!(0<=x && x<bound && x==std::floor(x))) throw std::invalid_argument("Bad Q4 index.");
    return int(x);
}
inline Plan& plan(PyObject* capsule) {
    auto* p=static_cast<Plan*>(PyCapsule_GetPointer(capsule,name));
    if (!p) throw std::invalid_argument("Expected a native Q4 plan.");
    if (p->busy) throw std::runtime_error("Q4 plan in use.");
    return *p;
}
inline void destroy(PyObject* capsule) {
    delete static_cast<Plan*>(PyCapsule_GetPointer(capsule,name));
}
template<PyObject* (*fn)(PyObject*)>
PyObject* invoke(PyObject*, PyObject* args) {
    try { return fn(args); }
    catch (const std::bad_alloc&) {return PyErr_NoMemory();}
    catch (const std::invalid_argument& e) {PyErr_SetString(PyExc_ValueError,e.what());}
    catch (const std::exception& e) {PyErr_SetString(PyExc_RuntimeError,e.what());}
    return nullptr;
}

PyObject* create(PyObject* args) {
    PyObject *nodes,*cells,*parameters,*hardening,*quadrature,*tools,*velocity,*enhanced=nullptr;
    if (!PyArg_ParseTuple(args,"OOOOOO!O|O",&nodes,&cells,&parameters,&hardening,
                           &quadrature,&PyTuple_Type,&tools,&velocity,&enhanced)) return nullptr;
    constexpr int width=23;
    Input geom(nodes,8),conn(cells,width),spec(parameters,5),table(hardening,2),
          rule(quadrature,2),vel(velocity,6);
    const int n=geom.size()/8,m=conn.size()/width,l=rule.size()/2;
    if (conn.b.ndim!=2 || conn.b.shape[1]!=width)
        throw std::invalid_argument("Expected Q4 cells with nodal reference areas.");
    auto a=spec.data();
    if (spec.size()!=5 || l<3 || l>101 || vel.size()/6!=n || !(a[2]>0 && a[3]>0 && a[4]>0))
        throw std::invalid_argument("Bad section or time step.");
    auto p=std::make_unique<Plan>(n,m,l,PyTuple_GET_SIZE(tools),a[4]);
    p->hardening.assign(table.data(),table.data()+table.size());
    auto ep=p->hardening.data();
    p->section={{a[0],a[1],ep,ep+table.size()/2,table.size()/2},a[2],a[3],l,p->rule.data()};
    if (!valid(p->section.law)) throw std::invalid_argument("Invalid Q4 J2 table.");
    for (int i=0;i<l;++i)
        p->rule[i]={rule.data()[2*i],rule.data()[2*i+1]};
    for (int i=0;i<n;++i) {
        auto x=geom.data()+8*i;
        if (!(x[3]>0 && x[4]>0 && x[5]>0 && x[7]>0 && x[7]<=a[2])) throw std::invalid_argument("Nonpositive Q4 inertia.");
        p->nodes[i]={{x[0],x[1],x[2]},x[3],x[4],x[5],integer(x[6],64),x[7]};
        auto& v=p->accepted.nodes[i].v;
        std::memcpy(&v,vel.data()+6*i,sizeof v);
        p->accepted.work.kinetic+=.5*(x[4]*sq(v.x)+x[5]*sq(v.d));
    }
    for (int i=0;i<m;++i) {
        auto x=conn.data()+width*i;
        auto& cell=p->cells[i];
        for (int j=0;j<4;++j) {
            cell.id[j]=integer(x[j],n);
            if (!(x[19+j]>0)) throw std::invalid_argument("Nonpositive Q4 corner area.");
            cell.nodal_area[j]=x[19+j];
            cell.dx[j]=x[4+j]; cell.dy[j]=x[8+j]; cell.hg[j]=x[12+j];
        }
        cell.area=x[16];
        cell.stiffness=x[17];
        cell.twist=x[18];
    }
    if (enhanced) {
        Input k(enhanced,6);
        if (k.size()/6!=m) throw std::invalid_argument("Expected one Q4 correction per cell.");
        const auto& law=p->section.law;
        const double sy=law.sy[law.count-1];
        // With |sigma_vm| <= sy, plane stress gives
        // E sigma:S:sigma <= 2(1-nu) sy^2. Bound only the correction.
        const double limit=2.*(1.-law.nu)*sy*sy*p->section.gauge/law.E;
        for (int i=0;i<m;++i) {
            auto& cell=p->cells[i];
            const auto v=k.data()+6*i;
            cell.xx=v[0]; cell.xy=v[1]; cell.yy=v[2];
            cell.rx=v[3]; cell.ry=v[4]; cell.rz=v[5];
            cell.bound=cell.area*limit;
            if (!(cell.bound>0. && std::isfinite(cell.bound)))
                throw std::invalid_argument("Invalid Q4 stabilization energy scale.");
        }
    }
    for (Py_ssize_t i=0;i<PyTuple_GET_SIZE(tools);++i) {
        PyObject* pair=PyTuple_GET_ITEM(tools,i);
        if (!PyTuple_Check(pair) || PyTuple_GET_SIZE(pair)!=2)
            throw std::invalid_argument("Expected triangle geometry and contact data.");
        Input t(PyTuple_GET_ITEM(pair,0),9), opt(PyTuple_GET_ITEM(pair,1),12);
        if (opt.size()!=12) throw std::invalid_argument("Bad tool data.");
        p->tools.emplace_back(t.data(),t.size()/9,n,a[2],opt.data());
        auto b=opt.data()+9;
        p->accepted.contacts[i].position={b[0],b[1],b[2]};
        for (int j=0;j<n;++j)
            p->accepted.shear[i*n+j]=p->tools[i].initial(j,p->nodes[j].initial,
                                                         p->accepted.contacts[i].position,p->nodes[j].contact_gauge);
    }
    auto* capsule=PyCapsule_New(p.get(),name,destroy);
    if (capsule) p.release();
    return capsule;
}

PyObject* run(PyObject* args) {
    PyObject *handle,*path;
    int count,workers;
    if (!PyArg_ParseTuple(args,"OiOi",&handle,&count,&path,&workers)) return nullptr;
    if (workers<1 || workers>64) throw std::invalid_argument("Expected 1 to 64 Q4 workers.");
    auto& p=plan(handle);
    Input input(path,1);
    const size_t stride=3*p.tools.size();
    if (count<=0 || size_t(input.size())!=std::max(size_t(1),stride*size_t(count)))
        throw std::invalid_argument("Bad Q4 motion length.");
    std::vector<double> motion(input.data(),input.data()+input.size());
    p.busy=true;
    auto* gil=PyEval_SaveThread();
    try {
        p.lanes.resize(std::min(size_t(workers),p.cells.size()));
        for (int i=0;i<count;++i)
            p.advance(motion.data()+i*stride);
    } catch (...) {
        PyEval_RestoreThread(gil);
        p.busy=false;
        throw;
    }
    PyEval_RestoreThread(gil);
    p.busy=false;
    return PyLong_FromSize_t(p.increment);
}

// Snapshot layout contains only numerical fields, never a pointer, a
// candidate cache, or the partly written trial state.
static_assert(sizeof(Motion)==18*8 && sizeof(Chart)==6*8 && sizeof(Layer)==4*8 &&
              sizeof(ContactReport)==16*8 && sizeof(Work)==8*8 && sizeof(Slip)==7*8 && sizeof(Vec)==3*8);
template<class Op> void fields(Frame& f,Op visit) {
    auto apply=[&](auto& v) {
        if (!v.empty()) visit(v.data(),v.size()*sizeof(v[0]));
    };
    apply(f.nodes); apply(f.internal); apply(f.external); apply(f.chart); apply(f.layers);
    apply(f.shear); apply(f.contacts); visit(&f.work,sizeof(f.work));
}
size_t bytes(Frame& f) {
    size_t n=0;
    fields(f,[&](void*, size_t s){n+=s;});
    return n;
}
// Only when a summary is requested. Do not scan layers on the force
// history path or expose mutable storage to callers.
PyObject* summary(PyObject* args) {
    PyObject* h;
    if (!PyArg_ParseTuple(args,"O",&h)) return nullptr;
    const auto& p=plan(h);
    const auto& law=p.section.law;
    const double limit=law.ep[law.count-1];
    double peak=0;
    Py_ssize_t cells=0, points=0;
    const auto& state=p.accepted;
    for (size_t i=0;i<state.layers.size();i+=p.section.count) {
        bool outside=false;
        for (int j=0;j<p.section.count;++j) {
            const double ep=state.layers[i+j].peeq;
            peak=std::max(peak,ep);
            if (ep>limit) { ++points; outside=true; }
        }
        if (outside) ++cells;
    }
    return Py_BuildValue("dddnn",state.work.idle,limit,peak,cells,points);
}

PyObject* snapshot(PyObject* args) {
    PyObject* h;
    int reports=0;
    if (!PyArg_ParseTuple(args,"O|p",&h,&reports)) return nullptr;
    auto& p=plan(h);
    auto& a=p.accepted;
    const size_t n=a.contacts.size()*sizeof(ContactReport);
    auto* raw=PyBytes_FromStringAndSize(nullptr,reports ? n+sizeof(Work) : bytes(a));
    if (!raw) return nullptr;
    char* cursor=PyBytes_AS_STRING(raw);
    if (reports) {
        if (n) std::memcpy(cursor,a.contacts.data(),n);
        std::memcpy(cursor+n,&a.work,sizeof(Work));
    } else fields(a,[&](void* f,size_t s){std::memcpy(cursor,f,s);cursor+=s;});
    return Py_BuildValue("KN",static_cast<unsigned long long>(p.increment),raw);
}
PyObject* restore(PyObject* args) {
    PyObject *h,*state;
    Py_ssize_t increment;
    if (!PyArg_ParseTuple(args,"OnO",&h,&increment,&state)) return nullptr;
    auto& p=plan(h);
    Input input(state,1);
    if (p.increment || increment<0 || size_t(input.size())*8!=bytes(p.trial))
        throw std::invalid_argument("Invalid Q4 restart.");
    auto cursor=reinterpret_cast<const char*>(input.data());
    fields(p.trial,[&](void* f,size_t n){std::memcpy(f,cursor,n);cursor+=n;});
    for (auto& a:p.trial.layers)
        if (a.peeq<0) throw std::invalid_argument("Negative plastic strain in Q4 restart.");
    for (auto& n:p.trial.nodes)
        if (std::abs(sq(ez+n.u.d)-1)>1.e-12)
            throw std::invalid_argument("Invalid director in Q4 restart.");
    std::swap(p.accepted,p.trial);
    p.increment=size_t(increment);
    Py_RETURN_NONE;
}
PyObject* probe(PyObject* args) {
    PyObject *h,*data;
    if (!PyArg_ParseTuple(args,"OO",&h,&data)) return nullptr;
    auto& p=plan(h);
    Input input(data,6);
    if (size_t(input.size()/6)!=p.nodes.size())
        throw std::invalid_argument("Wrong Q4 probe size.");
    std::vector<Dof> x(p.nodes.size());
    std::memcpy(x.data(),input.data(),sizeof(Dof)*x.size());
    p.residual(x.data());
    for (size_t i=0;i<x.size();++i) x[i]=p.points[i].internal;
    return Py_BuildValue("y#y#d",reinterpret_cast<char*>(x.data()),Py_ssize_t(x.size()*sizeof(Dof)),
                         reinterpret_cast<char*>(p.trial.layers.data()),
                         Py_ssize_t(p.trial.layers.size()*sizeof(Layer)),p.trial.work.hourglass);
}
} // namespace afm_q4
