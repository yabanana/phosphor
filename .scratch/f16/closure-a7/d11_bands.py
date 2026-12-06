#!/usr/bin/env python3
"""Decision D11 (report only, F15 CSM): quantify the horizontal acne bands of the ghost room floor in the CSM capture against the RT capture.

  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I .scratch/f16/closure-a7/d11_bands.py CSM.pfm RT.pfm [OUT.png]

The two captures are the `blend-ghost-none` room under the scene sun with F14 off (tests-batch.sh, `d11-csm` and `d11-rt`: the same command but
`--rt off --shadows csm` against `--rt on --shadows rt`).  The floor is lit at a grazing angle (the sun is 20 degrees above the horizon), so a
receiver-plane self-shadow shows as bands that run along the floor's rows.  Per patch (rows R0..R1, columns C0..C1) the luminance is detrended
by a cubic fit of its row means (the perspective gradient); `row_rms` is the RMS of the detrended row means (banding along y), `col_rms` the same
for the column means (a control: vertical structure of the patch), both relative to the patch mean.  A band-free floor has row_rms near col_rms
(the RT capture); banding makes row_rms exceed col_rms.  The output PNG puts the two captures side by side (tone mapped x / (1 + x)).
"""
import pathlib
import struct
import sys
import zlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tools"))
import f16_reference as ref  # noqa: E402

PATCHES = {"left-floor": (520, 700, 400, 540), "centre-floor": (560, 700, 560, 720)}  # rows R0..R1, columns C0..C1 (1280 x 720 captures)


def luminance(image):
    return 0.2126 * image[..., 0] + 0.7152 * image[..., 1] + 0.0722 * image[..., 2]


def detrended_rms(values):
    x = np.linspace(-1.0, 1.0, len(values))
    fit = np.polyval(np.polyfit(x, values, 3), x)
    return float(np.sqrt(np.mean((values - fit) ** 2)))


def band_stats(lum, rows, columns):
    patch = lum[rows[0]:rows[1], columns[0]:columns[1]].astype(np.float64)
    mean = float(patch.mean())
    return {"mean": mean, "row_rms": detrended_rms(patch.mean(axis=1)) / mean, "col_rms": detrended_rms(patch.mean(axis=0)) / mean}


def write_png(path, rgb8):
    height, width, _ = rgb8.shape
    raw = b"".join(b"\x00" + rgb8[y].tobytes() for y in range(height))

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    pathlib.Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
                                   chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def main(argv):
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    csm, rt = (ref.read_pfm(pathlib.Path(p)) for p in argv[:2])
    for name, (r0, r1, c0, c1) in PATCHES.items():
        rows, columns = (r0, r1), (c0, c1)
        a, b = band_stats(luminance(csm), rows, columns), band_stats(luminance(rt), rows, columns)
        print(f"{name}: csm mean {a['mean']:.4f} row_rms {a['row_rms']:.5f} col_rms {a['col_rms']:.5f} | rt mean {b['mean']:.4f} "
              f"row_rms {b['row_rms']:.5f} col_rms {b['col_rms']:.5f} | row/col ratio csm {a['row_rms'] / max(a['col_rms'], 1e-12):.2f} "
              f"rt {b['row_rms'] / max(b['col_rms'], 1e-12):.2f}")
    if len(argv) == 3:
        side = np.concatenate([csm, rt], axis=1)
        mapped = side / (1.0 + side)
        write_png(argv[2], np.clip(np.power(mapped, 1 / 2.2) * 255.0 + 0.5, 0, 255).astype(np.uint8))
        print(f"wrote {argv[2]} (left: CSM, right: RT)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
