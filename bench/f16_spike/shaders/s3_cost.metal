// F16-S2: MLAB on the tile.  One library per layer format (the host defines MLAB_F1 / MLAB_F2 / MLAB_F3, and
// MLAB_NO_ROG for case c).  See s23_mlab.h.
#include "s23_mlab.h"

#if defined(MLAB_F1)
MLAB_INSTANTIATE(k4, IbF1<4>)
MLAB_INSTANTIATE(k2, IbF1<2>)
#elif defined(MLAB_F2)
MLAB_INSTANTIATE(k6, IbF2<6>)
MLAB_INSTANTIATE(k2, IbF2<2>)
#elif defined(MLAB_F3)
MLAB_INSTANTIATE(k5, IbF3<5>)
MLAB_INSTANTIATE(k2, IbF3<2>)
#endif
