"""One-hop geometric consistency check against distance fraud (Drones revision, attack A16).

An insider that forges its own DS-TWR timestamps makes BOTH ends of each of its links compute the same wrong
distance, so reciprocity sees nothing.  Distances between honest drones, however, cannot be forged, and the
distances claimed by the suspect must be realisable by a point in 3D together with them.

Verifier i tests every known neighbour v with 5-point Cayley-Menger tuples {v, c, a, b, e}: the anchors
{c, a, b, e} are i itself and neighbours that report a distance to v; the tested entry is d(v, c), all other entries
are the verifier's own distances or pair-averaged RU reports.  For each tuple the exact CM residual
e = d(v, c) - (nearest distance consistent with the other nine entries) is computed (verify._cm_z).

Attribution.  A forging anchor would corrupt the tuples that contain it, which could frame an honest v next to a
forger.  The score of v is therefore the minimum, over all sets E of at most f anchors other than i, of the median
|e| over the well-conditioned tuples that avoid E.  A forger v stays inconsistent whichever anchors are removed;
an honest v becomes consistent once its (at most f) forging anchors are removed.  v is convicted if its score exceeds
tau_ML, calibrated (quantile 1 - alpha/4) on attack-free runs with seeds disjoint from the evaluation seeds."""
from itertools import combinations
import numpy as np
from .verify import _cm_z, _pair, SD_MAX

MAX_ANCH = 6          # anchors per suspect besides the verifier
MIN_TUPLES = 4        # tuples needed for a score (otherwise: no evidence)


def _dist(CD, own_i, i, a, b):
    if a == i or b == i:
        o = b if a == i else a
        x = own_i[o]
        return x if np.isfinite(x) else CD[o, i]
    return _pair(CD, a, b)


def ml_scores(i, G1, own_i, CD, known, f, sig, dev, rng):
    """Returns {v: score [m]} for the known neighbours of verifier i with enough well-conditioned tuples."""
    mats, owner, quads = [], [], []
    for v in G1:
        v = int(v)
        if not known[v]:
            continue
        cand = [int(w) for w in G1 if w != v and known[w] and np.isfinite(_dist(CD, own_i, i, v, int(w)))]
        if len(cand) > MAX_ANCH:
            cand = [int(w) for w in rng.choice(cand, MAX_ANCH, replace=False)]
        S = ([i] if np.isfinite(_dist(CD, own_i, i, v, i)) else []) + cand
        if len(S) < 4:
            continue
        for quad in combinations(S, 4):
            P = (v,) + quad
            d = np.zeros((5, 5))
            okq = True
            for x in range(5):
                for y in range(x + 1, 5):
                    val = _dist(CD, own_i, i, P[x], P[y])
                    if not np.isfinite(val):
                        okq = False
                        break
                    d[x, y] = d[y, x] = val
                if not okq:
                    break
            if not okq:
                continue
            for role in range(4):                       # tested entry d(v, quad[role])
                order = [0, role + 1] + [k + 1 for k in range(4) if k != role]
                mats.append(d[np.ix_(order, order)])
                owner.append(v)
                quads.append(quad)
    if not mats:
        return {}
    e, sd = _cm_z(np.array(mats), sig, dev)
    ae, ok = np.abs(e), sd < SD_MAX
    owner = np.array(owner)
    out = {}
    for v in np.unique(owner):
        idx = np.flatnonzero((owner == v) & ok)
        if idx.size < MIN_TUPLES:
            continue
        anch = sorted({w for t in idx for w in quads[t] if w != i})
        best = np.inf
        for r in range(0, f + 1):
            for E in combinations(anch, r):
                sel = [t for t in idx if not set(quads[t]) & set(E)]
                if len(sel) >= MIN_TUPLES:
                    best = min(best, float(np.median(ae[sel])))
        if np.isfinite(best):
            out[int(v)] = best
    return out
