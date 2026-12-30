"""
The layout problem for one demand as a mixed-integer linear program (MILP).

f[i, j] = loaded trips from workstation i to workstation j.

  x[m, c] in {0, 1}   workstation m has the configuration c (site, reference corner, shape).
                      One configuration per workstation, one workstation per site.

  loaded travel       for each flow f[i, j] > 0, a variable y[ij, p, q] >= 0 for each pair of points, with
                        sum_q y[ij, p, q] = [P_i = p]   and   sum_p y[ij, p, q] = [D_j = q],
                      where [P_i = p] is the sum of x[i, c] over the configurations c whose pickup point is p.
                      With x binary, y is 1 for the pair (P_i, D_j) only: the linearisation is exact.

  empty travel        g[q, p] >= 0, the empty trips from delivery point q to pickup point p, with
                        sum_p g[q, p] = trips arriving at q   and   sum_q g[q, p] = trips leaving p.
                      The numbers of trips do not depend on the layout, only the points do.

  objective           loaded + empty travel = FLPEnv.cost_of(layout)

Symmetry: the 8 images of a layout have the same cost. The model keeps one of them, the canonical layout, the same
one as in the environment of PPO (see `canonical_rule`).
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from flp.problem.environment import CONFIGS_PER_SITE


@dataclass
class Problem:
    """minimise cost . v   subject to   row_lower <= matrix v <= row_upper,   lower <= v <= upper,   v integer where stated."""
    cost: np.ndarray
    matrix: csr_matrix
    row_lower: np.ndarray
    row_upper: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    integer: np.ndarray
    n: int

    def layout(self, values):
        """The layout given by the x variables, which come first."""
        n_configs = self.n * CONFIGS_PER_SITE
        return np.argmax(values[:self.n * n_configs].reshape(self.n, n_configs), axis=1).astype(np.int64)


# --------------------------------------------------------------------------------------------- symmetry
def canonical_rule(env):
    """
    A layout is canonical when its configurations, read from workstation 1 to N in the order of `env.rank`, come first
    among its 8 images.

    Workstation 1 decides in most cases: it must take the first of the 8 images of its configuration, which only removes
    variables. Two images can still be equal for workstation 1 when a mirror does not change its configuration (an
    I shape on the axis of the mirror; this exists on the 3 x 3 grid, not on 2 x 2 or 4 x 4). Workstation 2 then decides
    in the same way for this mirror, or workstation 3 if workstation 2 is not changed either, and so on.

    Returns (first, ties):
      first  for each configuration: allowed for workstation 1?
      ties   one (tied, later, moved, depth) per mirror: tied = configurations of workstation 1 that it does not change,
             later = configurations whose image comes first, moved = configurations that it changes, depth = index of the
             last workstation that may have to decide
    """
    here, image, rank = np.arange(len(env.rank)), env.symmetric, env.rank
    first = rank == rank[image].min(axis=0)
    by_mirror = {}
    for c in np.flatnonzero(first):
        for g in range(len(image)):
            if image[g, c] == c and (image[g] != here).any():
                by_mirror.setdefault(g, []).append(int(c))
    ties = []
    for g, tied in by_mirror.items():
        moved = image[g] != here
        sites_on_axis = len(set((here[~moved] // CONFIGS_PER_SITE).tolist()))
        ties.append((np.array(tied), rank[image[g]] < rank, moved, min(sites_on_axis, env.n - 1)))
    return first, ties


def canonical_rows(env):
    """
    The ties as constraints on x: [([(workstation, configuration), ...], coefficients, upper bound), ...].
    For a mirror and k = 2, 3, ...: if workstation 1 is tied and the mirror does not change workstations 2 to k-1, then
    workstation k may not take a configuration whose image comes first:
      sum x[1, tied] + sum x[k, later] - sum_{1 < j < k} x[j, moved] <= 1
    """
    rows = []
    for tied, later, moved, depth in canonical_rule(env)[1]:
        for k in range(1, depth + 1):
            cols = [(0, int(c)) for c in tied] + [(k, int(c)) for c in np.flatnonzero(later)]
            vals = [1.0] * len(cols)
            for j in range(1, k):
                cols += [(j, int(c)) for c in np.flatnonzero(moved)]
                vals += [-1.0] * int(moved.sum())
            rows.append((cols, vals, 1.0))
    return rows


# ------------------------------------------------------------------------------------------------ model
class _Rows:
    """The constraint matrix, built row by row."""

    def __init__(self):
        self.rows, self.cols, self.vals, self.lower, self.upper = [], [], [], [], []

    def add(self, cols, vals, lower, upper):
        self.rows += [len(self.lower)] * len(cols)
        self.cols += list(cols)
        self.vals += list(vals)
        self.lower.append(lower)
        self.upper.append(upper)

    def matrix(self, n_vars):
        return coo_matrix((self.vals, (self.rows, self.cols)), shape=(len(self.lower), n_vars)).tocsr()


def build_model(env, demand, symmetry=True):
    """The Problem for one demand. symmetry=False keeps the 8 images of each layout (used in the tests only)."""
    n, f = env.n, np.asarray(demand, dtype=float)
    n_configs = n * CONFIGS_PER_SITE
    P, D = np.unique(env.pickup), np.unique(env.delivery)      # points that can hold a pickup, a delivery
    at_p = [np.flatnonzero(env.pickup == p) for p in P]        # configurations whose pickup point is P[a]
    at_d = [np.flatnonzero(env.delivery == q) for q in D]      # configurations whose delivery point is D[b]
    n_p, n_d = len(P), len(D)
    flows = [(i, j, f[i, j]) for i in range(n) for j in range(n) if f[i, j] > 0]
    n_pairs = n_p * n_d

    # variables: x[m, c], then y[flow, a, b], then g[b, a]
    y0 = n * n_configs
    g0 = y0 + len(flows) * n_pairs
    n_vars = g0 + n_d * n_p
    x = lambda m, c: m * n_configs + c
    y = lambda k, a, b: y0 + k * n_pairs + a * n_d + b
    g = lambda b, a: g0 + b * n_p + a

    cost = np.zeros(n_vars)
    loaded_distance = env.dist[np.ix_(P, D)].ravel()
    for k, (_, _, trips) in enumerate(flows):
        cost[y0 + k * n_pairs:y0 + (k + 1) * n_pairs] = trips * loaded_distance
    cost[g0:] = env.dist[np.ix_(D, P)].ravel()

    rows = _Rows()
    for m in range(n):                                         # one configuration per workstation
        rows.add([x(m, c) for c in range(n_configs)], [1.0] * n_configs, 1, 1)
    for s in range(n):                                         # one workstation per site
        cols = [x(m, c) for m in range(n) for c in range(s * CONFIGS_PER_SITE, (s + 1) * CONFIGS_PER_SITE)]
        rows.add(cols, [1.0] * len(cols), 1, 1)
    for k, (i, j, _) in enumerate(flows):                      # loaded travel: y = [P_i = p] [D_j = q]
        for a in range(n_p):
            rows.add([y(k, a, b) for b in range(n_d)] + [x(i, c) for c in at_p[a]], [1.0] * n_d + [-1.0] * len(at_p[a]), 0, 0)
        for b in range(n_d):
            rows.add([y(k, a, b) for a in range(n_p)] + [x(j, c) for c in at_d[b]], [1.0] * n_p + [-1.0] * len(at_d[b]), 0, 0)
    arriving, leaving = f.sum(0), f.sum(1)
    for b in range(n_d):                                       # empty vehicles released at each delivery point
        held = [(m, c) for m in range(n) if arriving[m] > 0 for c in at_d[b]]
        rows.add([g(b, a) for a in range(n_p)] + [x(m, c) for m, c in held], [1.0] * n_p + [-arriving[m] for m, _ in held], 0, 0)
    for a in range(n_p):                                       # empty vehicles needed at each pickup point
        held = [(m, c) for m in range(n) if leaving[m] > 0 for c in at_p[a]]
        rows.add([g(b, a) for b in range(n_d)] + [x(m, c) for m, c in held], [1.0] * n_d + [-leaving[m] for m, _ in held], 0, 0)
    if not env.allow_overlap:                                  # at most one pickup or delivery per point
        for point in np.union1d(P, D):
            held = [(m, c) for m in range(n) for c in np.flatnonzero((env.pickup == point) | (env.delivery == point))]
            rows.add([x(m, c) for m, c in held], [1.0] * len(held), 0, 1)

    lower, upper = np.zeros(n_vars), np.full(n_vars, np.inf)
    upper[:g0] = 1.0
    if symmetry:                                               # only the canonical layout of each family of 8
        for cols, vals, limit in canonical_rows(env):
            rows.add([x(m, c) for m, c in cols], vals, -np.inf, limit)
        upper[:n_configs][~canonical_rule(env)[0]] = 0.0
    integer = np.arange(n_vars) < y0
    row_lower, row_upper = np.array(rows.lower, dtype=float), np.array(rows.upper, dtype=float)
    return Problem(cost, rows.matrix(n_vars), row_lower, row_upper, lower, upper, integer, n)
