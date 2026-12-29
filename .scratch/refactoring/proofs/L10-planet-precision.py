# float32 model of atmoTransmittance's ground test (shaders/atmosphere_common.h:62-64): r = length(world - planetCenter) < bottomRadius -> 0.
# numpy float32 with sqrt(x*x + y*y + z*z); Metal's length() may round differently, so rates are the model's, not the device's.
import numpy as np, sys
R = np.float32(sys.argv[1]); rng = np.random.default_rng(1); n = 200000
for y0, y1 in [(-2,-1),(-1,-.5),(-.5,-.25),(-.25,0),(0,.25),(.25,.5),(.5,1),(1,2)]:
    x, z = (rng.uniform(-120,120,n).astype(np.float32) for _ in range(2)); y = rng.uniform(y0,y1,n).astype(np.float32)
    ry = (y + R).astype(np.float32); r = np.sqrt(x*x + ry*ry + z*z, dtype=np.float32)
    print(f"y in [{y0},{y1}): transmittance forced to 0 {np.mean(r < R)*100:6.2f} %, sky segment invalid (r < R - 0.5) {np.mean(r < np.float32(R - np.float32(.5)))*100:6.2f} %")
