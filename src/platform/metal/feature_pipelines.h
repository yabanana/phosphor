#pragma once

// F16.46 (WP UNION) review round 1 (T3): FeaturePipelines and TransmissionPipelines live in renderer/feature_pipelines.h (portable,
// templated on the cache); the Metal owners include this header for both and PipelineCache.
#include "platform/metal/pipeline_cache.h"
#include "renderer/feature_pipelines.h"
