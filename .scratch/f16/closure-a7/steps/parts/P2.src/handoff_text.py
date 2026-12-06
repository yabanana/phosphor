"""Build the drafted docs/F16_HANDOFF.md text for boxes 26b:106 and 27:119 from the attempt-5 published summaries (no hand transcription)."""
import re
import sys

A5 = "/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/build/f16-final-a5/rows/08"
S3 = ("declared vs exact two-refraction slab (30 deg, 0.3 m, ior 1.5): mean 2.70e-02 max 7.38e-02 (published, not asserted)")


def sections(path):
    text = open(path).read()
    head = re.search(r"^commit `([0-9a-f]+)`, binary `([0-9a-f]+)`, (.*)$", text, re.M)
    out = {}
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        key = block.split(" ", 1)[0]
        worst = re.search(r"^worst object mean ([0-9.]+) \(limit ([0-9.]+)\), worst p95 ([0-9.]+) \(limit ([0-9.]+)\), floor ([0-9.]+)", block, re.M)
        pooled = re.search(r"^pooled glass mask \(information, not gated\): mean ([0-9.]+), p95 ([0-9.]+), (\d+) pixels", block, re.M)
        rows = re.findall(r"^\| ((?:thin|volume) [^|]*) \| (\d+) \| ([0-9.]+) \| ([0-9.]+) \| \w+ \|$", block, re.M)
        out[key] = (worst, pooled, rows)
    return head, out


def render(title, path):
    head, data = sections(path)
    lines = [f"**{title}** (`--engine-arg=--transmission --engine-arg=raster`, own RT configuration `--rt on --reflections rt`; commit `{head.group(1)[:8]}`, "
             f"binary `{head.group(2)[:12]}`, {head.group(3)}; summary `build/f16-final-a5/rows/08/{path.split('/')[-3]}/r1/summary.md`)", ""]
    for key, (worst, pooled, rows) in data.items():
        lines.append(f"- `{key}`: pooled glass mask mean {pooled.group(1)}, p95 {pooled.group(2)} ({pooled.group(3)} px); worst object mean {worst.group(1)} "
                     f"(limit {worst.group(2)}), worst p95 {worst.group(3)} (limit {worst.group(4)}).")
        lines.append("  per object (pixels, mean, p95): " + "; ".join(f"{name.strip()} ({px}, {mean}, {p95})" for name, px, mean, p95 in rows) + ".")
    return "\n".join(lines)


print(render("26b", A5 + "/8.26b.f/r1/summary.md"))
print()
print(render("27", A5 + "/8.27.h/r1/summary.md"))
print()
print("Analytic slab gap of ticket 25's S3 (`tools/f16_raster_reference.py selftest --only S3`, printed by step STEPS.27-119-s3): " + S3)
sys.exit(0)
