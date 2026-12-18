"""F16 ticket 22 (brief 22b): the shared stdlib PNG module of the activation and absence backends.

  png_signature(path) -> (ihdr13, inflated_idat)   the equality key of two engine PNGs (R11)
  decode(path) -> (width, height, bytes_per_pixel, rows)   diagnostics only; non-interlaced 8-bit colour types 2 and 6
  diff_box(a, b) -> (count, (x0, y0, x1, y1) | None)       over two decoded images of the same size

Equality by signature: `stbi_write_png` (src/platform/metal/frame_capture.cpp:44-53, stb's default filter and compression) picks each row's
filter by a deterministic rule over that row's pixels and compresses deterministically, so equal pixels give equal filtered rows and equal
filtered rows give equal pixels after unfiltering: two engine PNGs are equal iff their IHDR bytes and inflated IDAT streams are equal.
Inflating is zlib's C code (decoding 360 frames of 960 x 540 in pure Python would not fit the 270 s budget of a backend call).
"""
import struct
import zlib

MAGIC = b"\x89PNG\r\n\x1a\n"
CHANNELS = {2: 3, 6: 4}


def _chunks(data):
    """[(type, payload)] of a PNG byte string; raises ValueError on a bad magic, a truncated chunk or a missing IEND."""
    if data[:8] != MAGIC:
        raise ValueError("not a PNG (bad magic)")
    chunks, at = [], 8
    while at < len(data):
        if at + 8 > len(data):
            raise ValueError("truncated chunk header")
        length, kind = struct.unpack(">I4s", data[at:at + 8])
        end = at + 8 + length
        if end + 4 > len(data):
            raise ValueError(f"truncated {kind.decode('latin-1')} chunk")
        chunks.append((kind, data[at + 8:end]))
        at = end + 4
        if kind == b"IEND":
            break
    if not chunks or chunks[-1][0] != b"IEND":
        raise ValueError("missing IEND")
    return chunks


def _parts(path):
    with open(path, "rb") as handle:
        chunks = _chunks(handle.read())
    if chunks[0][0] != b"IHDR" or len(chunks[0][1]) != 13:
        raise ValueError("missing IHDR")
    idat = b"".join(payload for kind, payload in chunks if kind == b"IDAT")
    if not any(kind == b"IDAT" for kind, _ in chunks):
        raise ValueError("missing IDAT")
    inflater = zlib.decompressobj()
    inflated = inflater.decompress(idat) + inflater.flush()
    if not inflater.eof:
        raise ValueError("truncated IDAT stream")
    return chunks[0][1], inflated


def png_signature(path):
    """(the 13 IHDR data bytes, the inflated concatenation of the IDAT chunks)."""
    return _parts(path)


def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def decode(path):
    """(width, height, bytes_per_pixel, rows) with `rows` a list of `height` byte strings of width * bytes_per_pixel (filters undone)."""
    header, inflated = _parts(path)
    width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", header)
    if depth != 8 or color not in CHANNELS or compression != 0 or filtering != 0 or interlace != 0:
        raise ValueError(f"unsupported PNG (depth {depth}, colour type {color}, interlace {interlace})")
    bpp = CHANNELS[color]
    stride = width * bpp
    if len(inflated) != height * (stride + 1):
        raise ValueError("IDAT length does not match the IHDR")
    rows, prior = [], bytes(stride)
    for y in range(height):
        base = y * (stride + 1)
        kind, raw = inflated[base], inflated[base + 1:base + 1 + stride]
        row = bytearray(raw)
        if kind == 0:
            pass
        elif kind == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 255
        elif kind == 2:
            for i in range(stride):
                row[i] = (row[i] + prior[i]) & 255
        elif kind == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prior[i]) >> 1)) & 255
        elif kind == 4:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                corner = prior[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth(left, prior[i], corner)) & 255
        else:
            raise ValueError(f"unknown filter type {kind}")
        prior = bytes(row)
        rows.append(prior)
    return width, height, bpp, rows


def diff_box(a, b):
    """(count of differing pixels, inclusive bounding box (x0, y0, x1, y1) or None) of two decoded images of the same size."""
    if a[:3] != b[:3]:
        raise ValueError("images differ in size or format")
    width, height, bpp, _ = a
    count, x0, y0, x1, y1 = 0, width, height, -1, -1
    for y in range(height):
        row_a, row_b = a[3][y], b[3][y]
        if row_a == row_b:
            continue
        for x in range(width):
            if row_a[x * bpp:(x + 1) * bpp] != row_b[x * bpp:(x + 1) * bpp]:
                count += 1
                x0, x1 = min(x0, x), max(x1, x)
                y0, y1 = min(y0, y), max(y1, y)
    return count, ((x0, y0, x1, y1) if count else None)
