"""L09: free bits of the subsurface history alpha (shaders/subsurface_accumulate.metal, saPack / saUnpack).
Exhaustive over every half in [0, 60000] and the boundary counts.  Today the word is always a subnormal float;
a 7-bit material tag in bits 24-30 (1 + code % 127) keeps depth and count, is always finite and always normal."""
import struct
def half_bits(x): return struct.unpack('<H', struct.pack('<e', x))[0]
top = half_bits(60000.0)
sub = finite = normal = lossless = total = 0
for h in range(top + 1):
    for count in (0, 1, 2, 64, 254, 255):
        now = (h << 8) | count
        exp = (now >> 23) & 0xFF
        sub += exp == 0
        for tag in (1, 2, 63, 126, 127):
            w = now | (tag << 24); e = (w >> 23) & 0xFF
            total += 1; finite += e != 255; normal += e != 0
            lossless += (w & 0xFF) == count and ((w >> 8) & 0xFFFF) == h and (w >> 24) == tag
n = (top + 1) * 6
print(f"today: {sub} of {n} words are subnormal")
print(f"tagged: {total} words, finite {finite}, normal {normal}, lossless {lossless}")
assert sub == n and total == finite == normal == lossless
# negative control: an 8-bit tag of 128 is subnormal again, so the tag range matters
w = (128 << 24) | (half_bits(1.0) << 8) | 1
assert ((w >> 23) & 0xFF) == 0
print("tag 128 control: subnormal, as expected")
# adjacent material codes never share a tag
assert all((1 + c % 127) != (1 + (c + 1) % 127) for c in range(1 << 20))
print("PASS")
