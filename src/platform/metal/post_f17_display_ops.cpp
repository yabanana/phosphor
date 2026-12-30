// F17 ticket 07: stub stage, never present. The integration ticket of this stage replaces this file.
#include "platform/metal/post_f17_chain.h"
#include <fstream>
#include <stdexcept>
#include <string>

namespace phosphor {
namespace {

class PostDisplayOpsStub final : public PostStage {
public:
    bool present(const PostSettings &) const override { return false; }
    u64 version() const override { return 0; }
    rg::TextureRef addToGraph(rg::RenderGraph &, const PostStageIO &io) override { return io.color; }
    rg::TextureRef captureSource(u32) const override { return rg::TextureRef{}; }
};

} // namespace

std::unique_ptr<PostStage> makePostDisplayOpsStage(MetalContext &, PipelineCache &, const PostSettings &settings) {
    if (!settings.grade.lutPath.empty() && !std::ifstream(settings.grade.lutPath, std::ios::binary)) throw std::runtime_error("--grade-lut: cannot read " + settings.grade.lutPath);
    return std::make_unique<PostDisplayOpsStub>();
}

} // namespace phosphor
