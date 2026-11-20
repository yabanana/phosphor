#include "d_common.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <thread>
#include <unistd.h>

#include "f16_common.h"

namespace f16d {

namespace {
NS::String* nsstr(const std::string& s) { return NS::String::string(s.c_str(), NS::UTF8StringEncoding); }
std::string str(NS::String* s) { return s && s->utf8String() ? s->utf8String() : ""; }
} // namespace

std::vector<LogCollector::Message> LogCollector::snapshot() {
    std::lock_guard<std::mutex> lock(mutex);
    return messages;
}

MTL::LogState* makeLogState(soc::Context& ctx, MTL::LogLevel level, const std::shared_ptr<LogCollector>& collector,
                            std::string* error) {
    error->clear();
    MTL::LogStateDescriptor* d = MTL::LogStateDescriptor::alloc()->init();
    d->setLevel(level);
    d->setBufferSize(1 << 20);
    NS::Error* err = nullptr;
    MTL::LogState* state = ctx.device()->newLogState(d, &err);
    d->release();
    if (!state) {
        *error = "newLogState: " + f16::errorText(err);
        return nullptr;
    }
    ctx.keep(state);
    std::shared_ptr<LogCollector> keepAlive = collector;
    state->addLogHandler([keepAlive](NS::String* subsystem, NS::String* category, MTL::LogLevel logLevel, NS::String* message) {
        LogCollector::Message m;
        m.subsystem = str(subsystem);
        m.category  = str(category);
        m.text      = str(message);
        m.level     = static_cast<long>(logLevel);
        {
            std::lock_guard<std::mutex> lock(keepAlive->mutex);
            keepAlive->messages.push_back(std::move(m));
        }
        keepAlive->count.fetch_add(1);
    });
    return state;
}

MTL::Library* compileLibrary(soc::Context& ctx, const std::string& file, bool enableLogging, std::string* error) {
    error->clear();
    const std::string path = std::string(F16_SHADER_DIR) + "/" + file;
    std::ifstream in(path);
    if (!in) {
        *error = "cannot read shader " + path;
        return nullptr;
    }
    std::stringstream ss;
    ss << in.rdbuf();
    MTL::CompileOptions* opts = MTL::CompileOptions::alloc()->init();
    opts->setLanguageVersion(MTL::LanguageVersion4_0);
    opts->setEnableLogging(enableLogging);
    NS::Error* err = nullptr;
    MTL::Library* lib = ctx.device()->newLibrary(nsstr(ss.str()), opts, &err);
    opts->release();
    if (!lib) {
        *error = file + ": " + f16::errorText(err);
        return nullptr;
    }
    ctx.keep(lib);
    return lib;
}

MTL::ComputePipelineState* makeCompute(soc::Context& ctx, MTL::Library* library, const std::string& function,
                                       MTL::ShaderValidation validation, std::string* error) {
    error->clear();
    MTL4::LibraryFunctionDescriptor* f = MTL4::LibraryFunctionDescriptor::alloc()->init();
    f->setLibrary(library);
    f->setName(nsstr(function));
    MTL4::PipelineOptions* po = MTL4::PipelineOptions::alloc()->init();
    po->setShaderValidation(validation);
    MTL4::ComputePipelineDescriptor* d = MTL4::ComputePipelineDescriptor::alloc()->init();
    d->setComputeFunctionDescriptor(f);
    d->setOptions(po);
    NS::Error* err = nullptr;
    MTL::ComputePipelineState* p = ctx.compiler()->newComputePipelineState(d, nullptr, &err);
    d->release();
    po->release();
    f->release();
    if (!p) {
        *error = "compute pipeline " + function + ": " + f16::errorText(err);
        return nullptr;
    }
    ctx.keep(p);
    return p;
}

Rig::Rig(soc::Context& ctx) : ctx_(ctx) {
    allocator_ = ctx.device()->newCommandAllocator();
    cmd_       = ctx.device()->newCommandBuffer();
    event_     = ctx.device()->newSharedEvent();
}

Rig::~Rig() {
    if (event_) event_->release();
    if (cmd_) cmd_->release();
    if (allocator_) allocator_->release();
}

Outcome Rig::run(MTL::LogState* logState, const std::function<void(MTL4::CommandBuffer*)>& encode, u32 timeoutMs) {
    struct Shared {
        std::atomic<bool> got{false};
        std::mutex m;
        std::string error;
        double ms = 0;
    };
    auto shared = std::make_shared<Shared>();
    allocator_->reset();
    if (logState) {
        MTL4::CommandBufferOptions* o = MTL4::CommandBufferOptions::alloc()->init();
        o->setLogState(logState);
        cmd_->beginCommandBuffer(allocator_, o);
        o->release();
    } else {
        cmd_->beginCommandBuffer(allocator_);
    }
    encode(cmd_);
    cmd_->endCommandBuffer();

    MTL4::CommitOptions* co = MTL4::CommitOptions::alloc()->init();
    co->addFeedbackHandler([shared](MTL4::CommitFeedback* fb) {
        {
            std::lock_guard<std::mutex> lock(shared->m);
            if (fb->error()) shared->error = f16::errorText(fb->error());
            shared->ms = (fb->GPUEndTime() - fb->GPUStartTime()) * 1000.0;
        }
        shared->got = true;
    });
    const MTL4::CommandBuffer* bufs[] = {cmd_};
    ctx_.queue()->commit(bufs, 1, co);
    co->release();
    ctx_.queue()->signalEvent(event_, ++value_);

    Outcome out;
    out.completed = event_->waitUntilSignaledValue(value_, timeoutMs);
    // The feedback handler runs shortly after completion: wait for it (bounded).
    const auto t0 = std::chrono::steady_clock::now();
    while (!shared->got && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    out.feedbackSeen = shared->got;
    {
        std::lock_guard<std::mutex> lock(shared->m);
        out.feedbackError = shared->error;
        out.gpuMs         = shared->ms;
    }
    return out;
}

void encodeDispatch(soc::Context& ctx, MTL4::CommandBuffer* cmd, MTL::ComputePipelineState* pipeline,
                    const std::vector<u64>& addresses, u32 threads, u32 threadsPerGroup) {
    MTL4::ComputeCommandEncoder* e = cmd->computeCommandEncoder();
    for (u32 i = 0; i < addresses.size() && i < 3; ++i) ctx.table()->setAddress(addresses[i], i);
    e->setComputePipelineState(pipeline);
    e->setArgumentTable(ctx.table());
    e->dispatchThreads(MTL::Size::Make(threads, 1, 1), MTL::Size::Make(threadsPerGroup, 1, 1));
    e->endEncoding();
}

u32 settleLogs(const std::shared_ptr<LogCollector>& collector, u32 expected, u32 maxMs) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed  = [&] {
        return static_cast<u32>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
    };
    while (collector->count.load() < expected && elapsed() < maxMs) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    // settling time: messages that arrive after the expected ones (bounded)
    u32 last = collector->count.load();
    for (int i = 0; i < 20 && elapsed() < maxMs + 300; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        last = collector->count.load();
    }
    return last;
}

void StderrCapture::begin() {
    char tmpl[] = "/tmp/f16_d_stderr_XXXXXX";
    const int fd = mkstemp(tmpl);
    if (fd < 0) return;
    path_  = tmpl;
    saved_ = dup(2);
    dup2(fd, 2);
    close(fd);
}

std::string StderrCapture::end() {
    if (saved_ < 0) return "";
    dup2(saved_, 2);
    close(saved_);
    saved_ = -1;
    std::ifstream in(path_);
    std::stringstream ss;
    ss << in.rdbuf();
    std::remove(path_.c_str());
    std::string s = ss.str();
    if (s.size() > 16384) s.resize(16384);
    return s;
}

bool contains(const std::string& text, const char* needle) { return text.find(needle) != std::string::npos; }

} // namespace f16d
