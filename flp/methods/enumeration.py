"""
The optimum by enumeration, for 4 workstations only (480,000 layouts, one per family of 8 symmetric layouts).
Used in the unit tests to check the MILP, and as an independent reference.
"""
from itertools import permutations, product

import numpy as np

from flp.problem.environment import CONFIGS_PER_SITE

_LAYOUTS = {}


def canonical_layouts(env):
    """Every canonical layout, one per row."""
    assert env.n == 4, 'the enumeration is only possible for 4 workstations'
    if env.allow_overlap not in _LAYOUTS:
        inside = np.array(list(product(range(CONFIGS_PER_SITE), repeat=4)), dtype=np.int64)
        layouts = np.concatenate([inside + np.array(sites, dtype=np.int64) * CONFIGS_PER_SITE for sites in permutations(range(4))])
        if not env.allow_overlap:
            points = np.sort(np.concatenate((env.pickup[layouts], env.delivery[layouts]), axis=1), axis=1)
            layouts = layouts[~(points[:, 1:] == points[:, :-1]).any(axis=1)]
        base = env.n * CONFIGS_PER_SITE
        keys = []
        for symmetry in env.symmetric:
            key = np.zeros(len(layouts), dtype=np.int64)
            for m in range(4):
                key = key * base + env.rank[symmetry[layouts[:, m]]]
            keys.append(key)
        _LAYOUTS[env.allow_overlap] = layouts[keys[0] == np.min(keys, axis=0)]
    return _LAYOUTS[env.allow_overlap]


def optimum(env, demand):
    """
    (cost, layout). The loaded travel is a lower bound of the cost, so the layouts are examined by increasing loaded
    travel, until it exceeds the best cost.
    """
    layouts = canonical_layouts(env)
    env.set_demand(demand)
    p, d = env.pickup[layouts], env.delivery[layouts]
    loaded = (env.dist[p[:, :, None], d[:, None, :]] * env.demand[None]).sum(axis=(1, 2))
    best, best_layout = np.inf, None
    for i in np.argsort(loaded, kind='stable'):
        if loaded[i] >= best - 1e-9:
            break
        cost = env.cost_of(layouts[i])
        if cost < best - 1e-9:
            best, best_layout = cost, layouts[i].copy()
    return float(best), best_layout
