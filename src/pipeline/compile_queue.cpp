#include "pipeline/compile_queue.h"
#include "core/profile.h"

#include <cstdio>
#include <exception>
#include <utility>

#if defined(__APPLE__) || defined(__linux__)
#include <pthread.h>
#endif

namespace phosphor::pipe {

namespace {

void nameCurrentThread(u32 index) {
#if defined(__APPLE__) || defined(__linux__)
    char name[32];
#if defined(__APPLE__)
    std::snprintf(name, sizeof(name), "phosphor-compile-%u", index);
#else
    // Linux limit: 15 chars + NUL, so a shorter prefix.
    std::snprintf(name, sizeof(name), "phosphor-cmp-%u", index);
#endif
#endif
#if defined(__APPLE__)
    pthread_setname_np(name); // macOS: names the calling thread only
    PH_THREAD_NAME(name);
#elif defined(__linux__)
    pthread_setname_np(pthread_self(), name);
    PH_THREAD_NAME(name);
#else
    (void)index;
#endif
}

} // namespace

CompileQueue::CompileQueue(u32 workers, ThreadInit threadInit) : threadInit_(std::move(threadInit)) {
    if (workers == 0) workers = 1;
    threads_.reserve(workers);
    for (u32 i = 0; i < workers; ++i) threads_.emplace_back([this, i] { workerMain(i); });
}

CompileQueue::~CompileQueue() {
    decltype(queue_) dropped; // queued jobs never run; destroyed outside the lock
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
        dropped.swap(queue_);
    }
    workCv_.notify_all();
    idleCv_.notify_all();
    // Cancel queued captures/promises before waiting for in-flight work.
    // Destroy outside mutex_: cancellation can release user-owned resources.
    dropped.clear();
    for (auto& t : threads_) t.join();
}

void CompileQueue::submit(CompilePriority priority, Job job, Job onThrow) {
    if (!job) return;
    {
        std::lock_guard lock(mutex_);
        if (stop_) return; // destructor running: a running job submitting more work
        queue_.emplace(priority, Item{std::move(job), std::move(onThrow)});
    }
    workCv_.notify_one();
}

void CompileQueue::waitIdle() {
    std::unique_lock lock(mutex_);
    idleCv_.wait(lock, [this] { return running_ == 0 && queue_.empty(); });
}

size_t CompileQueue::outstanding() const {
    std::lock_guard lock(mutex_);
    return queue_.size() + running_;
}

void CompileQueue::workerMain(u32 id) {
    nameCurrentThread(id);
    if (threadInit_) threadInit_(id);

    std::unique_lock lock(mutex_);
    for (;;) {
        workCv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
        if (stop_) return;

        Item item = std::move(queue_.begin()->second);
        queue_.erase(queue_.begin());
        ++running_;
        lock.unlock();

        try {
            PH_ZONE("Compile job");
            item.job();
        } catch (...) {
            // A throwing job must never kill the worker; the exception is dropped.
            if (item.onThrow) item.onThrow();
        }
        item = {}; // destroy captures before the job counts as finished

        lock.lock();
        --running_;
        if (running_ == 0 && queue_.empty()) idleCv_.notify_all();
    }
}

} // namespace phosphor::pipe
