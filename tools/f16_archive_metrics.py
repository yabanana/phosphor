#!/usr/bin/env python3
"""Archive metrics of the Phosphor pipeline archive (F16 01a; reproduces docs/F15_HANDOFF.md:190 and commit 06750122).

  --script FILE            descriptor count per array and in total of a pipelines script (shaders/pipelines.mtl4-json:
                           `pipeline_descriptors` holds four arrays; 1664 + 251 + 654 + 94 = 2663 on the F15 tree)
  --expect-descriptors N   (needs --script) exit 1 when the total differs, printing both numbers
  --archive FILE           size of the native archive in bytes
  --fat FILE               Mach-O fat header (magic 0xCAFEBABE, or 0xCBFEBABE as written by today's metal-tt, W1-R3) of
                           a PHOSPHOR_ARCHIVE_ARCHS=floor archive, parsed directly (big-endian 32-bit
                           fat_header / fat_arch, only the header is read): slice count, every offset and size, last offset, total
  --budget-bytes B         limit for --fat (default 3 800 000 000, decimal bytes): exit 1 ("over budget") when the last slice
                           offset is at or above it (each fat_arch.offset is 32 bits, cmake/PipelineArchive.cmake:18-25)
Every option is usable alone; with no option the exit code is 2.
Exit: 0 all checks met, 1 a check failed or an input is not what it claims to be, 2 usage or an unreadable file.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

ARRAYS = ("compute_pipeline_descriptors", "mesh_render_pipeline_descriptors", "render_pipeline_descriptors",
          "tile_render_pipeline_descriptors")
FAT_MAGIC = 0xCAFEBABE
FAT_MAGIC_GPU = 0xCBFEBABE  # F16 ticket 45 / W1-R3: today's metal-tt multi-arch GPU archive; the same big-endian 32-bit fat_arch table
FAT_MAGICS = (FAT_MAGIC, FAT_MAGIC_GPU)
DEFAULT_BUDGET = 3_800_000_000
MAX_SLICES = 256


def descriptor_counts(path):
    """{array name: descriptor count}; ValueError when the script lacks `pipeline_descriptors` or one of the four arrays."""
    document = json.loads(Path(path).read_text())
    arrays = document.get("pipeline_descriptors") if isinstance(document, dict) else None
    if not isinstance(arrays, dict):
        raise ValueError("no pipeline_descriptors object")
    counts = {}
    for name in ARRAYS:
        if not isinstance(arrays.get(name), list):
            raise ValueError(f"pipeline_descriptors has no array {name}")
        counts[name] = len(arrays[name])
    return counts


def parse_fat_header(path):
    """{"slices", "entries": [(offset, size)], "last_offset", "total", "magic"} of a 32-bit big-endian fat file whose magic is 0xcafebabe
    or 0xcbfebabe (today's metal-tt GPU archive); reads the header only.  `last_offset` is the largest slice offset, `total` the
    largest end (offset + size); ValueError for anything else (FAT_MAGIC_64, the little-endian forms, any other magic)."""
    with open(path, "rb") as handle:
        head = handle.read(8)
        if len(head) < 8:
            raise ValueError("file shorter than a fat header")
        magic, count = struct.unpack(">II", head)
        if magic not in FAT_MAGICS:
            raise ValueError(f"not a 32-bit big-endian fat header (magic {magic:#010x}; accepted 0xcafebabe, 0xcbfebabe)")
        if count == 0 or count > MAX_SLICES:
            raise ValueError(f"implausible slice count {count}")
        body = handle.read(20 * count)
    if len(body) < 20 * count:
        raise ValueError(f"header declares {count} slices but holds {len(body) // 20}")
    entries = []
    for index in range(count):
        _cpu, _sub, offset, size, _align = struct.unpack(">iiIII", body[20 * index:20 * index + 20])
        entries.append((offset, size))
    return {"slices": count, "entries": entries, "last_offset": max(o for o, _ in entries),
            "total": max(o + s for o, s in entries), "magic": magic}


def check_script(path, expected):
    counts = descriptor_counts(path)
    total = sum(counts.values())
    for name in ARRAYS:
        print(f"descriptors: {name}: {counts[name]}")
    print(f"descriptors: total: {total}")
    if expected is not None and total != expected:
        print(f"descriptors: expected {expected}, got {total}")
        return 1
    return 0


def check_fat(path, budget):
    info = parse_fat_header(path)
    print(f"fat: slices: {info['slices']}")
    for index, (offset, size) in enumerate(info["entries"], start=1):
        print(f"fat: slice {index}: offset {offset} size {size}")
    print(f"fat: last offset: {info['last_offset']} bytes ({info['last_offset'] / 1e9:.3f} GB)")
    print(f"fat: total: {info['total']} bytes ({info['total'] / 1e9:.3f} GB)")
    if info["last_offset"] >= budget:
        print(f"fat: over budget (last offset {info['last_offset']} >= {budget})")
        return 1
    print(f"fat: within budget (last offset below {budget})")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--script", type=Path)
    parser.add_argument("--expect-descriptors", type=int)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--fat", type=Path)
    parser.add_argument("--budget-bytes", type=int, default=DEFAULT_BUDGET)
    options = parser.parse_args(argv)
    if options.script is None and options.archive is None and options.fat is None:
        parser.print_usage(sys.stderr)
        print("f16_archive_metrics: give at least one of --script, --archive, --fat", file=sys.stderr)
        return 2
    if options.expect_descriptors is not None and options.script is None:
        print("f16_archive_metrics: --expect-descriptors needs --script", file=sys.stderr)
        return 2
    for path in (options.script, options.archive, options.fat):
        if path is not None and not path.is_file():
            print(f"f16_archive_metrics: no such file: {path}", file=sys.stderr)
            return 2
    status = 0
    try:
        if options.script is not None:
            status |= check_script(options.script, options.expect_descriptors)
        if options.archive is not None:
            size = options.archive.stat().st_size
            print(f"archive: {size} bytes ({size / 1e6:.1f} MB)")
        if options.fat is not None:
            status |= check_fat(options.fat, options.budget_bytes)
    except (ValueError, OSError, json.JSONDecodeError) as problem:
        print(f"f16_archive_metrics: refused: {problem}", file=sys.stderr)
        return 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
