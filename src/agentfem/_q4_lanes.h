// SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace afm_q4 {
// Reuse workers across windows. Only disjoint indices are written. Assembly,
// reduction, failure selection and acceptance always follow canonical order.
class Lanes {
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors;
    std::condition_variable start, done;
    std::mutex lock;
    std::function<void(size_t)> body;
    size_t epoch=0, pending=0;
    bool stop=false;
    void apply(size_t lane) noexcept {
        try { body(lane); }
        catch (...) {errors[lane]=std::current_exception();}
    }
    void worker(size_t lane) {
        std::unique_lock<std::mutex> guard(lock);
        size_t consumed=0;
        for (;;) {
            start.wait(guard,[&]{return stop || consumed!=epoch;});
            if (stop) return;
            consumed=epoch;
            guard.unlock();
            apply(lane);
            guard.lock();
            if (!--pending) done.notify_one();
        }
    }
    void shutdown() {
        {std::lock_guard<std::mutex> guard(lock); stop=true;}
        start.notify_all();
        for (auto& t:threads) t.join();
        threads.clear();
    }
public:
    ~Lanes() { shutdown(); }
    void resize(size_t count) {
        if (count==threads.size()+1) return;
        shutdown();
        stop=false; epoch=0;
        errors.resize(count);
        try {
            for (size_t j=1;j<count;++j) threads.emplace_back(&Lanes::worker,this,j);
        } catch (...) {
            shutdown();
            throw;
        }
    }
    template<class F> void run(size_t n,F fn) {
        const size_t count=threads.size()+1;
        if (count==1) return fn(0,n);
        std::unique_lock<std::mutex> guard(lock);
        body=[&](size_t j){fn(j*n/count,(j+1)*n/count);};
        for (auto& p:errors) p=nullptr;
        ++epoch;
        pending=count-1;
        guard.unlock();
        start.notify_all();
        apply(0);
        guard.lock();
        done.wait(guard,[&]{return !pending;});
        body=nullptr;
        for (auto& p:errors) if (p) std::rethrow_exception(p);
    }
};
} // namespace afm_q4
