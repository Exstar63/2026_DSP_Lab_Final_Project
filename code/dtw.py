"""Dynamic time warping between two feature sequences (frames x coefficients).

DTW lines up two utterances said at different speeds: it finds the warping path
through the frame-to-frame distance matrix with the smallest total cost. We use
the steps (1,0), (0,1), (1,1), a Sakoe-Chiba band (the path may not stray more
than DTW_BAND of the length from the diagonal) and divide the total cost by the
path length, so long and short utterances give comparable distances."""
import numpy as np

import config as C


def frame_dist(a, b):
    """Euclidean distance between every frame of a and every frame of b, (len a, len b)."""
    d2 = np.sum(a * a, 1)[:, None] + np.sum(b * b, 1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.maximum(d2, 0))


def dtw(a, b, band=C.DTW_BAND, with_path=True):
    """Returns (normalised distance, path). path = array of (i, j) pairs from (0, 0)
    to (len a - 1, len b - 1): frame i of a is aligned with frame j of b."""
    n, m = len(a), len(b)
    cost = frame_dist(a, b)
    # band around the straight line from (0,0) to (n-1,m-1), at least |n-m| wide
    w = max(int(np.ceil(band * max(n, m))), abs(n - m) + 1)
    D = np.full((n + 1, m + 1), np.inf)     # accumulated cost, D[0,0] = start
    L = np.zeros((n + 1, m + 1))            # path length to each cell
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        jc = int(round(i * m / n))           # diagonal position in row i
        for j in range(max(1, jc - w), min(m, jc + w) + 1):
            # predecessors: diagonal, up, left
            c_d, c_u, c_l = D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]
            if c_d <= c_u and c_d <= c_l:
                D[i, j], L[i, j] = c_d, L[i - 1, j - 1]
            elif c_u <= c_l:
                D[i, j], L[i, j] = c_u, L[i - 1, j]
            else:
                D[i, j], L[i, j] = c_l, L[i, j - 1]
            D[i, j] += cost[i - 1, j - 1]
            L[i, j] += 1
    if not np.isfinite(D[n, m]):
        return np.inf, None
    dist = D[n, m] / L[n, m]
    if not with_path:
        return float(dist), None
    # backtrack from the end, always to the cheapest predecessor
    i, j, path = n, m, [(n - 1, m - 1)]
    while (i, j) != (1, 1):
        cands = [(D[i - 1, j - 1], i - 1, j - 1), (D[i - 1, j], i - 1, j), (D[i, j - 1], i, j - 1)]
        _, i, j = min(cands, key=lambda c: c[0])
        path.append((i - 1, j - 1))
    return float(dist), np.array(path[::-1])


def map_frame(path, j_template):
    """First frame of the query (a) aligned with template frame j (b) on the path."""
    if path is None:
        return None
    hit = path[path[:, 1] >= j_template]
    return int(hit[0, 0]) if len(hit) else int(path[-1, 0])
