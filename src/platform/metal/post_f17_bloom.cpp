// F17 ticket 07: stub stage, never present. The integration ticket of this stage replaces this file.
#include "platform/metal/post_f17_chain.h"
#include <fstream>
#include <stdexcept>
#include <string>

namespace phosphor {
namespace {

class PostBloomStub final : public PostStage {
public:
    bool present(const PostSettings &) const override { return false; }
    u64 version() const override { return 0; }
    rg::TextureRef addToGraph(rg::RenderGraph &, const PostStageIO &io) override { return io.color; }
    rg::TextureRef captureSource(u32) const override { return rg::TextureRef{}; }
};

} // namespace

std::unique_ptr<PostStage> makePostBloomStage(MetalContext &, PipelineCache &, const PostSettings &settings) {
    if (!settings.bloom.dirtPath.empty() && !std::ifstream(settings.bloom.dirtPath, std::ios::binary)) throw std::runtime_error("--bloom-dirt: cannot read " + settings.bloom.dirtPath);
    return std::make_unique<PostBloomStub>();
}

} // namespace phosphor
