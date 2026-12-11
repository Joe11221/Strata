"""tools/gemma4/g4_layers.py - strata-gemma4 --dump-layers against llama.cpp's (the dump tool's --dump-layers): both
[pos][layer][n_embd] f32.  Prints, per layer, the relative difference ||a - b|| / ||b|| at the prompt's last position and
at chosen later positions (llama.cpp writes zeros for the rows its last layer does not keep: skipped)."""
import sys

import numpy as np

N, L = 2816, 30
a = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, L, N)   # strata
b = np.fromfile(sys.argv[2], dtype=np.float32).reshape(-1, L, N)   # llama.cpp
pos = [int(x) for x in sys.argv[3].split(",")]
n = min(len(a), len(b))
print(f"positions: strata {len(a)}, llama.cpp {len(b)}")
for p in pos:
    if p >= n:
        continue
    row = []
    for l in range(L):
        nb = np.linalg.norm(b[p, l])
        row.append(float(np.linalg.norm(a[p, l] - b[p, l]) / nb) if nb > 0 else float("nan"))
    print(f"pos {p}: " + " ".join(f"{v:.4f}" for v in row))
