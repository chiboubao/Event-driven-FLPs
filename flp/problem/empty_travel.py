"""
Optimal empty travel: a small transportation problem, solved exactly.

Each loaded trip leaves an empty vehicle at a delivery point and needs one at a pickup point.
With c[w, b] the distance from delivery point w to pickup point b:

    minimise    sum_wb  c[w, b] x[w, b]
    subject to  sum_b x[w, b] = supply[w],   sum_w x[w, b] = need[b],   x >= 0

Method: successive shortest paths (Bellman-Ford on the residual graph), compiled by numba. Without numba
the result is the same, but much slower.
"""
import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(**_):
        return lambda function: function

EPS = 1e-9


@njit(cache=True)
def _successive_shortest_paths(c, supply, need):
    nw, nb = c.shape
    s = supply.copy()
    d = need.copy()
    flow = np.zeros((nw, nb))
    dist_w = np.empty(nw)
    dist_b = np.empty(nb)
    pred_w = np.empty(nw, dtype=np.int64)
    pred_b = np.empty(nb, dtype=np.int64)
    total = 0.0
    remaining = s.sum()
    while remaining > EPS:
        for w in range(nw):
            dist_w[w] = 0.0 if s[w] > EPS else np.inf
            pred_w[w] = -1
        for b in range(nb):
            dist_b[b] = np.inf
            pred_b[b] = -1
        changed = True
        while changed:                             # shortest paths from the deliveries that still have vehicles
            changed = False
            for w in range(nw):
                dw = dist_w[w]
                if dw == np.inf:
                    continue
                for b in range(nb):
                    v = dw + c[w, b]
                    if v < dist_b[b] - EPS:
                        dist_b[b] = v
                        pred_b[b] = w
                        changed = True
            for w in range(nw):
                for b in range(nb):
                    if flow[w, b] > EPS and dist_b[b] != np.inf:
                        v = dist_b[b] - c[w, b]
                        if v < dist_w[w] - EPS:
                            dist_w[w] = v
                            pred_w[w] = b
                            changed = True
        sink = -1
        best = np.inf
        for b in range(nb):
            if d[b] > EPS and dist_b[b] < best:
                sink = b
                best = dist_b[b]
        if sink < 0:
            return -1.0, flow                      # infeasible: the totals are not equal
        amount = d[sink]
        b = sink
        source = -1
        while True:                                # largest amount that the path can carry
            w = pred_b[b]
            if pred_w[w] < 0:
                if s[w] < amount:
                    amount = s[w]
                source = w
                break
            b = pred_w[w]
            if flow[w, b] < amount:
                amount = flow[w, b]
        b = sink
        while True:                                # send it along the path
            w = pred_b[b]
            flow[w, b] += amount
            if pred_w[w] < 0:
                break
            b = pred_w[w]
            flow[w, b] -= amount
        s[source] -= amount
        d[sink] -= amount
        remaining -= amount
        total += amount * best
    return total, flow


def solve_transport(c, supply, need):
    """(optimal cost, optimal flow). supply and need are float arrays with equal totals."""
    total, flow = _successive_shortest_paths(np.ascontiguousarray(c, dtype=np.float64),
                                             np.ascontiguousarray(supply, dtype=np.float64),
                                             np.ascontiguousarray(need, dtype=np.float64))
    if total < 0:
        raise RuntimeError('the transportation problem is infeasible')
    return float(total), flow
