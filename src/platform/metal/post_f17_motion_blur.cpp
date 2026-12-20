// F17 ticket 07: stub stage, never present. The integration ticket of this stage replaces this file.
#include "platform/metal/post_f17_chain.h"

namespace phosphor {
namespace {

class PostMotionBlurStub final : public PostStage {
public:
    bool present(const PostSettings &) const override { return false; }
    u64 version() const override { return 0; }
    rg::TextureRef addToGraph(rg::RenderGraph &, const PostStageIO &io) override { return io.color; }
    rg::TextureRef captureSource(u32) const override { return rg::TextureRef{}; }
};

} // namespace

std::unique_ptr<PostStage> makePostMotionBlurStage(MetalContext &, PipelineCache &, const PostSettings &) {
    return std::make_unique<PostMotionBlurStub>();
}

} // namespace phosphor
