#pragma once

#include "scene/camera.h"
#include "testbench/testbench.h"

namespace phosphor {

struct LaunchOptions;
class SceneStore;

// One simulation lifetime. Updates advance even when the drawable is missing.
class BenchRun {
public:
    // The launch options are immutable and outlive the run.
    BenchRun(TestBenchType type, const LaunchOptions& options, float aspect);
    void setup(ECS&, GpuScene&, TextureManager&);
    struct Step {
        BenchStep simulation;
        bool cameraCut;
        bool resetReference;
    };
    [[nodiscard]] Step advance(const Input&, float measuredDt, u32 presented, float aspect);
    [[nodiscard]] BenchEvents update(BenchStep step, ECS&, const SceneStore&, u64 particleStep);
    [[nodiscard]] TestBenchType type() const { return type_; }
    [[nodiscard]] const TestBench& bench() const { return *bench_; }
    [[nodiscard]] const Camera& camera() const { return camera_; }
    [[nodiscard]] const Camera& renderCamera(); // Only after drawable acquisition.

private:
    const LaunchOptions& options_;
    const TestBenchType type_;
    std::unique_ptr<TestBench> bench_;
    Camera camera_;
    double time_ = 0;
    u32 updates_ = 0;
    u32 lastShot_ = 0; // Previous simulated shot, including updates without a drawable.
    bool orbit_ = false;
};

} // namespace phosphor
