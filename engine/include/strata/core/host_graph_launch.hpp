#pragma once

#include <cuda_runtime.h>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

namespace strata::core {

// Persistent worker thread for HostGraphLaunch: binds the device once at thread
// start and launches each verify window on wakeup without per-window thread
// create/join overhead. Joined only on teardown (~HostGraphLauncher).
class HostGraphLauncher {
public:
    HostGraphLauncher() = default;
    HostGraphLauncher(const HostGraphLauncher&) = delete;
    HostGraphLauncher& operator=(const HostGraphLauncher&) = delete;

    ~HostGraphLauncher() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_one();
        if (worker_.joinable()) worker_.join();
    }

    void submit(cudaGraphExec_t graph, cudaStream_t stream, int device) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!worker_.joinable()) {
                worker_ = std::thread([this] { run(); });
            }
            graph_ = graph;
            stream_ = stream;
            req_device_ = device;
            error_ = cudaSuccess;
            has_work_ = true;
            pending_.store(true, std::memory_order_release);
        }
        cv_work_.notify_one();
    }

    bool pending() const { return pending_.load(std::memory_order_acquire); }
    cudaError_t last_error() const { return error_; }

    cudaError_t wait() {
        if (pending_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this] { return !pending_.load(std::memory_order_acquire); });
        }
        return error_;
    }

private:
    void run() {
        for (;;) {
            cudaGraphExec_t g = nullptr;
            cudaStream_t s = nullptr;
            int dev = -1;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this] { return has_work_ || stop_; });
                if (stop_ && !has_work_) break;
                g = graph_;
                s = stream_;
                dev = req_device_;
                has_work_ = false;
            }
            cudaError_t err = cudaSuccess;
            if (dev != active_device_) {
                err = cudaSetDevice(dev);
                if (err == cudaSuccess) active_device_ = dev;
            }
            if (err == cudaSuccess) err = cudaGraphLaunch(g, s);
            if (err == cudaSuccess) (void) cudaStreamQuery(s);
            {
                std::lock_guard<std::mutex> lk(mu_);
                error_ = err;
                pending_.store(false, std::memory_order_release);
            }
            cv_done_.notify_one();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::thread worker_;
    bool stop_ = false;
    bool has_work_ = false;
    int active_device_ = -1;
    cudaGraphExec_t graph_ = nullptr;
    cudaStream_t stream_ = nullptr;
    int req_device_ = -1;
    cudaError_t error_ = cudaSuccess;
    std::atomic<bool> pending_{false};
};

// Instrumented cudaGraphLaunch may block until device work completes. A graph
// which waits for CPU doorbells must therefore launch outside its service thread.
// The caller still services exactly the same graph and observes the real launch
// error before synchronizing or publishing its output.
class HostGraphLaunch {
public:
    HostGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream, int device,
                    bool threaded, std::function<void()> release_waits,
                    HostGraphLauncher* launcher = nullptr)
        : stream_(stream), release_waits_(std::move(release_waits)) {
        if (threaded) {
            if (launcher != nullptr) {
                launcher_ = launcher;
            } else {
                owned_launcher_ = std::make_unique<HostGraphLauncher>();
                launcher_ = owned_launcher_.get();
            }
            launcher_->submit(graph, stream_, device);
        } else {
            error_ = cudaGraphLaunch(graph, stream_);
        }
    }
    HostGraphLaunch(const HostGraphLaunch&) = delete;
    HostGraphLaunch& operator=(const HostGraphLaunch&) = delete;

    ~HostGraphLaunch() {
        // On an early service failure, release the GPU's mapped waits before
        // waiting on a launcher that may be blocked behind those waits.
        if (launcher_ != nullptr && !finished_) {
            release_waits_();
            (void) launcher_->wait();
        }
    }

    bool pending() const { return launcher_ != nullptr ? launcher_->pending() : false; }
    cudaError_t status() const {
        if (pending()) return cudaSuccess;
        return launcher_ != nullptr ? launcher_->last_error() : error_;
    }
    cudaError_t query() const {
        if (pending()) return cudaErrorNotReady;
        const cudaError_t e = status();
        if (e != cudaSuccess) return e;
        return cudaStreamQuery(stream_);
    }
    cudaError_t finish() {
        if (launcher_ != nullptr && !finished_) {
            error_ = launcher_->wait();
        }
        finished_ = true;
        return error_;
    }

private:
    cudaStream_t stream_;
    std::function<void()> release_waits_;
    std::unique_ptr<HostGraphLauncher> owned_launcher_;
    HostGraphLauncher* launcher_ = nullptr;
    cudaError_t error_ = cudaSuccess;
    bool finished_ = false;
};

} // namespace strata::core
