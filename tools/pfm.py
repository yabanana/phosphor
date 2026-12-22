"""The one reader and writer of the linear PFM captures: `PF`, scale -1.0 (little-endian RGB float32), bottom row first in the file.
Values come and go top row first.  Whether they may be non-finite is the caller's rule."""
import array
import pathlib
import re

HEADER = re.compile(rb"PF\s+(\d+)\s+(\d+)\s+-1(?:\.0*)?\s")


def _flip(data, row):
    return b"".join(data[start:start + row] for start in range(len(data) - row, -1, -row))


def parse(data, name):
    """(width, height, array('f') of RGB values) of the bytes of a capture; ValueError names `name`."""
    header = HEADER.match(data)
    if not header:
        raise ValueError(f"{name}: not a PFM of header 'PF width height -1.0' (starts {data[:24]!r})")
    width, height = int(header[1]), int(header[2])
    payload = data[header.end():]
    if not width or not height or len(payload) != width * height * 12:
        raise ValueError(f"{name}: {len(payload)} bytes of pixels for a {width} x {height} PFM")
    return width, height, array.array("f", _flip(payload, width * 12))


def read(path):
    return parse(pathlib.Path(path).read_bytes(), path)


def write(path, width, height, pixels):
    """`pixels`: a float32 buffer (array('f'), numpy array) of width * height RGB values."""
    view = memoryview(pixels)
    if view.format != "f" or view.nbytes != width * height * 12:
        raise ValueError(f"{path}: a {width} x {height} PFM takes {width * height * 3} float32 values")
    pathlib.Path(path).write_bytes(b"PF\n%d %d\n-1.0\n" % (width, height) + _flip(view.tobytes(), width * 12))
