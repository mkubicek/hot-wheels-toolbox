"""List of all edges with their type and the viewing angles from which they can be used. Imported by the other scripts.

"groove" is a dark line, "edge" a step in colour. The two lips are taken as the first edge seen from the road, all
others as the edge nearest to the forecast.
"""

from jump3_photos.edges_first import ACROSS as W1
from jump3_photos.edges_first import BLUE as B1
from jump3_photos.edges_first import NAMES as N1

NAMES = list(N1)
TYPE = ["groove" if n[:2] in ("c1", "c2") else "edge" for n in NAMES]
ANGLES = [(8.0, 88.0) if n == "b_lip" else (95.0, 172.0) if n == "g_lip" else (0.0, 180.0) for n in NAMES]
SIDE = ["first" if n in ("b_lip", "g_lip") else "near" for n in NAMES]
BLUE = B1.copy()
ACROSS = W1.copy()
# floor to right-wall creases are hidden behind the wall for low views from the right: allowed angle in the n-h plane
# (0 = from the right, 90 = from above)
ANGLES_ACROSS = [(62.0, 172.0) if n[:3] in ("c_r", "gc_") else (0.0, 180.0) for n in NAMES]
