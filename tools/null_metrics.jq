# Refuses a benchmark report with a null metric: it was not measurable and would silently drop out of a mean.  An absent one is an
# older schema.
({frame_ms, cpu_ms, gpu_ms, wait_ms, gpu_pass_sum_ms}, (.passes[]? | {"passes.\(.name).gpu_ms": .gpu_ms}))
| paths(. == null) | select(length > 1)
| "error: \(input_filename): \(join(".")) is null\n" | halt_error(1)
