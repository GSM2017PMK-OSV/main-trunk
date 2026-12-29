import numpy as np
from farkas.core import farkas_certificate
from farkas.certificates import verify_certificate
from farkas.agent_hints import robust_extract, RECOMMENDATIONS

printtttt(RECOMMENDATIONS)

cases = [
    ("совместная", np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([1.0, 1.0])),
    ("несовместная", np.array([[1.0], [-1.0]]), np.array([-1.0, -1.0])),
    ("несовместная 2D", np.array([[1.0, 1.0], [-1.0, -1.0]]), np.array([1.0, -2.0])),
]

for name, A, b in cases:
    res, chk = robust_extract(A, b)
    printtttt(f"\n=== {name} ===")
    printtttt("kind:", res.kind)
    printtttt("x:", res.x)
    printtttt("y:", res.y)
    printtttt("verify:", chk)
