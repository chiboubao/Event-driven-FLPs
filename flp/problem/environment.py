"""
The layout problem for one transportation demand, as an environment for reinforcement learning. The same
class gives the cost of a layout and the possible moves to every method of the paper.

Layout       a vector with one integer per workstation, its configuration:
             configuration = 20 x site + 5 x reference corner (0 to 3) + shape (0 to 4)
Demand       demand[i, j] = loaded trips from the pickup point of workstation i to the delivery point of j
Cost         loaded travel (demand x shortest distance on the aisles) + optimal empty travel
Actions      for each workstation, 5 shapes and 2 rotations; then the exchange of the sites of two workstations

All distances are read in tables built once at the start, so an action takes a fraction of a millisecond.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import shortest_path

from flp.problem.empty_travel import solve_transport
from flp.problem.geometry import SHAPES, Workshop, point_key

WORKSHOPS = Path(__file__).resolve().parent / 'workshops'
N_SHAPES = len(SHAPES)
CONFIGS_PER_SITE = 4 * N_SHAPES              # 4 reference corners x 5 shapes
LOOKAHEAD_SCALE = 20.0                       # an action that saves 5% of the default cost gets +1 in its score


def next_keys(envs):
    """
    The key of the layout after each action (columns), for several copies of one environment (lines). Only the
    workstations that an action changes are counted again.
    """
    env = envs[0]
    parts, line, m, i = env._key_parts, env._key_line, env._first, env._swap
    x = env._second[i]
    now = parts[line + np.stack([e.layout for e in envs])]                  # (environment, workstation, symmetric image)
    new = line + np.stack([e._next if e.lookahead else e.all_next_layouts(e.layout) for e in envs])
    change = parts[new[:, env._every, m]] - now[:, m]                       # (environment, action, symmetric image)
    change[:, i] += parts[new[:, i, x]] - now[:, x]
    return (now.sum(axis=1)[:, None] + change).min(axis=2)


class FLPEnv:
    def __init__(self, n, episode_length=40, lookahead=True, canonical=True, allow_overlap=True, seed=None):
        """
        n:              number of workstations, one per site: 4, 9, 16, 25, 36 or 49 (a file of workshops/)
        episode_length: actions per episode
        lookahead:      add to the observation the cost that each action would save (see `savings`)
        canonical:      replace every layout by the first of its 8 symmetric images
        allow_overlap:  two points P or D may share a position (a direct hand-over between two workstations);
                        if False, such layouts are forbidden and `action_mask` excludes them
        """
        self.n = n
        self.episode_length = episode_length
        self.lookahead = lookahead
        self.canonical = canonical
        self.allow_overlap = allow_overlap
        self.rng = np.random.default_rng(seed)
        self._build_tables()
        self._build_actions()
        self.n_actions = len(self.actions)
        self.obs_size = 4 * n + 3 * n * n + 3 + (self.n_actions if lookahead else 0)
        self._caches = {}
        self._default_costs = {}
        self.demand, self.demand_id = np.zeros((n, n)), None
        self.reset()

    # ------------------------------------------------------------------------------------------ tables
    def _build_tables(self):
        n = self.n
        with open(WORKSHOPS / f'workshop_{n}.json') as f:
            data = json.load(f)
        self.workshop = shop = Workshop(data['sites'], data['positions'])
        assert len(shop.corners) == n

        # pickup and delivery point of every configuration
        n_configs = n * CONFIGS_PER_SITE
        points, pickup, delivery = {}, [], []
        self.configurations, self.xy = [], np.zeros((n_configs, 4))
        for c in range(n_configs):
            site, corner, shape = self.decode(c)
            self.configurations.append((site, shop.corners[site][corner], SHAPES[shape]))
            p, d = shop.pickup_delivery(*self.configurations[c])
            self.xy[c] = (*p, *d)
            pickup.append(points.setdefault(point_key(p), len(points)))
            delivery.append(points.setdefault(point_key(d), len(points)))
        self.pickup, self.delivery = np.array(pickup), np.array(delivery)
        self.xy_scaled = self.xy.copy()
        self.xy_scaled[:, [0, 2]] = (self.xy[:, [0, 2]] - shop.xmin) / (shop.xmax - shop.xmin)
        self.xy_scaled[:, [1, 3]] = (self.xy[:, [1, 3]] - shop.ymin) / (shop.ymax - shop.ymin)

        # shortest distance on the aisles between any two points
        nodes = {key: i for i, key in enumerate(shop.corner_at)}
        first = len(nodes)
        for key, i in points.items():
            nodes[key] = first + i
        aisles = lil_matrix((len(nodes), len(nodes)))
        for axis in (0, 1):
            for line in {key[axis] for key in shop.corner_at}:
                on_line = sorted(k for k in nodes if k[axis] == line)
                for a, b in zip(on_line[:-1], on_line[1:]):
                    length = (abs(a[0] - b[0]) + abs(a[1] - b[1])) / 2.0       # keys are 2 x coordinates
                    aisles[nodes[a], nodes[b]] = aisles[nodes[b], nodes[a]] = length
        self.dist = shortest_path(aisles.tocsr(), method='D', directed=False)[first:, first:].copy()
        assert np.all(np.isfinite(self.dist))
        self.dist_scale = float(self.dist.max())

        # symmetries: symmetric[g, c] = image of configuration c; rank = order used to choose the canonical image
        index = {triple: c for c, triple in enumerate(self.configurations)}
        self.symmetric = np.array([[index[shop.image(g, triple)] for triple in self.configurations]
                                   for g in shop.symmetries], dtype=np.int64)
        def order(c):
            return c // CONFIGS_PER_SITE, point_key(self.xy[c, :2]), point_key(self.xy[c, 2:])
        self.rank = np.zeros(n_configs, dtype=np.int64)
        self.rank[sorted(range(n_configs), key=order)] = np.arange(n_configs)

        self.default_layout = np.arange(n, dtype=np.int64) * CONFIGS_PER_SITE      # W1 on site 1, W2 on site 2, ...

        # keys: a random number for each (workstation, configuration); line m x n_configs + c holds the ones of the 8 images of c
        numbers = np.random.default_rng(0).integers(1, 2 ** 62, size=(n, n_configs), dtype=np.int64)
        self._key_parts = np.concatenate([numbers[m][self.symmetric].T for m in range(n)])
        self._key_line = np.arange(n) * n_configs

    def _build_actions(self):
        self.actions, self.action_names = [], []
        for m in range(self.n):
            for s, shape in enumerate(SHAPES):
                self.actions.append(('shape', m, s))
                self.action_names.append(f'W{m + 1}: {shape}')
            for turn, name in ((1, 'clockwise'), (-1, 'counterclockwise')):
                self.actions.append(('turn', m, turn))
                self.action_names.append(f'W{m + 1}: rotate {name}')
        for m, k in combinations(range(self.n), 2):
            self.actions.append(('swap', m, k))
            self.action_names.append(f'exchange the sites of W{m + 1} and W{k + 1}')
        kinds = np.array([a[0] for a in self.actions])
        self._first = np.array([a[1] for a in self.actions])
        self._second = np.array([a[2] for a in self.actions])
        self._shape, self._turn, self._swap = [np.flatnonzero(kinds == k) for k in ('shape', 'turn', 'swap')]
        self._every = np.arange(len(self.actions))

    # ----------------------------------------------------------------------------------------- layouts
    @staticmethod
    def decode(configuration):
        """(site, reference corner, shape) as integers."""
        site, rest = divmod(int(configuration), CONFIGS_PER_SITE)
        corner, shape = divmod(rest, N_SHAPES)
        return site, corner, shape

    def apply_action(self, layout, action):
        """The layout after an action (a new vector)."""
        kind, m, x = self.actions[action]
        new = layout.copy()
        if kind == 'shape':
            new[m] = layout[m] - layout[m] % N_SHAPES + x
        elif kind == 'turn':
            site, corner, shape = self.decode(layout[m])
            new[m] = site * CONFIGS_PER_SITE + ((corner + x) % 4) * N_SHAPES + shape
        else:                                # the sites are exchanged; each workstation keeps its corner and shape
            sm, sx = layout[m] // CONFIGS_PER_SITE, layout[x] // CONFIGS_PER_SITE
            new[m] = sx * CONFIGS_PER_SITE + layout[m] % CONFIGS_PER_SITE
            new[x] = sm * CONFIGS_PER_SITE + layout[x] % CONFIGS_PER_SITE
        return new

    def all_next_layouts(self, layout):
        """The layouts after each action, one per row (`apply_action` for all actions at once)."""
        new = np.repeat(layout[None, :], len(self.actions), axis=0)
        current = layout[self._first]
        i = self._shape
        new[i, self._first[i]] = current[i] - current[i] % N_SHAPES + self._second[i]
        i = self._turn
        site, rest = np.divmod(current[i], CONFIGS_PER_SITE)
        corner, shape = np.divmod(rest, N_SHAPES)
        new[i, self._first[i]] = site * CONFIGS_PER_SITE + ((corner + self._second[i]) % 4) * N_SHAPES + shape
        i = self._swap
        m, x = self._first[i], self._second[i]
        cm, cx = layout[m], layout[x]
        new[i, m] = (cx // CONFIGS_PER_SITE) * CONFIGS_PER_SITE + cm % CONFIGS_PER_SITE
        new[i, x] = (cm // CONFIGS_PER_SITE) * CONFIGS_PER_SITE + cx % CONFIGS_PER_SITE
        return new

    def random_layout(self):
        while True:
            layout = (self.rng.permutation(self.n) * CONFIGS_PER_SITE
                      + self.rng.integers(0, CONFIGS_PER_SITE, size=self.n))
            if not self.is_forbidden(layout):
                return layout

    def has_overlap(self, layout):
        points = np.concatenate((self.pickup[layout], self.delivery[layout]))
        return len(set(points.tolist())) < len(points)

    def is_forbidden(self, layout):
        return (not self.allow_overlap) and self.has_overlap(layout)

    def canonicalize(self, layout):
        """The first of the symmetric images of a layout, in the order given by `rank`."""
        images = self.symmetric[:, layout]
        keys = self.rank[images].tolist()
        return images[min(range(len(keys)), key=keys.__getitem__)]

    def key(self, layout):
        """
        One number per layout, the same for its symmetric images and, in practice, for no other layout: for each image,
        the sum of the random numbers of its (workstation, configuration) pairs; then the smallest of the 8 sums.
        """
        return int(self._key_parts[self._key_line + layout].sum(axis=0).min())

    def count_changes(self, old, new):
        """
        (workstations on another site, workstations whose site, corner or shape changed) between two layouts:
        the smallest numbers over the symmetric images of the new layout, which are the same solution.
        """
        images = self.symmetric[:, np.asarray(new)]
        old = np.asarray(old)
        sites = (images // CONFIGS_PER_SITE != old // CONFIGS_PER_SITE).sum(axis=1)
        any_change = (images != old).sum(axis=1)
        best = int(np.lexsort((any_change, sites))[0])
        return int(sites[best]), int(any_change[best])

    # -------------------------------------------------------------------------------------------- cost
    def set_demand(self, demand, demand_id=None):
        """demand_id: any hashable name; the empty travels already solved are then remembered for this demand."""
        self.demand = np.asarray(demand, dtype=float)
        assert self.demand.shape == (self.n, self.n)
        self.demand_id = demand_id
        peak = self.demand.max()
        self.demand_scaled = self.demand / peak if peak > 0 else self.demand
        leaving, arriving = self.demand.sum(1), self.demand.sum(0)
        self._needs = np.flatnonzero(leaving > 0)          # workstations whose pickup point needs empty vehicles
        self._frees = np.flatnonzero(arriving > 0)         # workstations whose delivery point releases them
        self._need = leaving[self._needs].astype(float)
        self._supply = arriving[self._frees].astype(float)
        self._cache = self._caches.setdefault(demand_id, {}) if demand_id is not None else {}

    def clear_cache(self):
        """Forget the empty travels already solved, so that no method benefits from the work of another."""
        self._caches.clear()

    def _empty_travel(self, p, d):
        """(cost, flow): flow[w, b] = empty trips from the delivery point of _frees[w] to the pickup point of _needs[b]."""
        if not len(self._needs) or not len(self._frees):
            return 0.0, None
        dw, pb = d[self._frees], p[self._needs]
        key = dw.tobytes() + pb.tobytes()
        solution = self._cache.get(key)
        if solution is None:
            solution = solve_transport(self.dist[dw][:, pb], self._supply, self._need)
            if len(self._cache) < 500_000:
                self._cache[key] = solution
        return solution

    def cost_of(self, layout):
        """Total travel cost of a layout for the current demand."""
        p, d = self.pickup[layout], self.delivery[layout]
        return float((self.demand * self.dist[p][:, d]).sum()) + self._empty_travel(p, d)[0]

    def _evaluate(self):
        """Cost, loaded distances and empty flow of the current layout."""
        p, d = self.pickup[self.layout], self.delivery[self.layout]
        self._loaded_dist = self.dist[p][:, d]
        empty, self._flow = self._empty_travel(p, d)
        self.cost = float((self.demand * self._loaded_dist).sum()) + empty

    def savings(self):
        """
        Cost saved by each action, in share of the cost of the default layout, if the empty vehicles keep their
        current routes. New routes can only be cheaper, so the true saving is at least this value.
        """
        new = self._next = self.all_next_layouts(self.layout)
        p, d = self.pickup[new], self.delivery[new]
        cost = (self.dist[p[:, :, None], d[:, None, :]] * self.demand[None]).sum(axis=(1, 2))
        if self._flow is not None:
            dw, pb = d[:, self._frees], p[:, self._needs]
            cost = cost + (self.dist[dw[:, :, None], pb[:, None, :]] * self._flow[None]).sum(axis=(1, 2))
        return (self.cost - cost) / self.default_cost

    # ---------------------------------------------------------------------------------------- episodes
    def reset(self, demand=None, demand_id=None, start=None):
        """Start an episode for a demand (default: the current one) from a layout (default: the default layout)."""
        if demand is None:
            demand, demand_id = self.demand, self.demand_id
        self.set_demand(demand, demand_id)
        cost = self._default_costs.get(demand_id) if demand_id is not None else None
        if cost is None:
            cost = max(self.cost_of(self.default_layout), 1e-9)
            if demand_id is not None:
                self._default_costs[demand_id] = cost
        self.default_cost = cost                           # the scale of the rewards
        layout = self.default_layout.copy() if start is None else np.array(start, dtype=np.int64)
        self.layout = self.canonicalize(layout) if self.canonical else layout
        self.t = 0
        self._evaluate()
        self.start_cost = self.best_cost = self.cost
        self.best_layout = self.layout.copy()
        return self.observation()

    def step(self, action):
        """
        Reward = (cost before - cost after) / cost of the default layout. The rewards of an episode add up to the
        share of the default cost that was removed.
        """
        new = self.apply_action(self.layout, action)
        self.t += 1
        if self.is_forbidden(new):                         # only when overlaps are forbidden
            reward = -0.05
        else:
            before = self.cost
            self.layout = self.canonicalize(new) if self.canonical else new
            self._evaluate()
            if self.cost < self.best_cost - 1e-9:
                self.best_cost, self.best_layout = self.cost, self.layout.copy()
            reward = (before - self.cost) / self.default_cost
        return self.observation(), float(reward), self.t >= self.episode_length

    def action_mask(self):
        """Allowed actions (all of them when overlaps are allowed)."""
        if self.allow_overlap:
            return np.ones(self.n_actions, dtype=bool)
        new = self.all_next_layouts(self.layout)
        points = np.sort(np.concatenate((self.pickup[new], self.delivery[new]), axis=1), axis=1)
        return (points[:, 1:] != points[:, :-1]).all(axis=1)

    def observation(self):
        """
        [positions of P and D (4N) | distances P_i -> D_j (N^2) | demand (N^2) | share of each flow in the cost (N^2) |
        cost, best cost, elapsed time | saving of each action (only with lookahead)]
        """
        parts = [self.xy_scaled[self.layout].ravel(),
                 (self._loaded_dist / self.dist_scale).ravel(),
                 self.demand_scaled.ravel(),
                 (self.demand * self._loaded_dist / self.default_cost).ravel(),
                 (self.cost / self.default_cost, self.best_cost / self.default_cost, self.t / self.episode_length)]
        if self.lookahead:
            parts.append(LOOKAHEAD_SCALE * self.savings())
        return np.concatenate(parts).astype(np.float32)

    # ----------------------------------------------------------------------------------------- display
    def render(self, path=None):
        """The current layout as the graph of the workshop, with its cost: an image (height x width x 3), saved if a path is given."""
        from flp.plotting import picture                   # here, because the methods do not need matplotlib
        return picture(self, self.layout, path)

    def points(self, layout):
        """{'P1': (x, y), 'D1': (x, y), 'P2': ...}"""
        out = {}
        for m, c in enumerate(layout, start=1):
            out[f'P{m}'], out[f'D{m}'] = tuple(self.xy[c, :2]), tuple(self.xy[c, 2:])
        return out

    def describe(self, layout):
        lines = []
        for m, c in enumerate(layout, start=1):
            site, _, shape = self.configurations[c]
            x = self.xy[c]
            lines.append(f'  W{m}: site {site + 1}, {shape:<13} P = ({x[0]:g}, {x[1]:g})  D = ({x[2]:g}, {x[3]:g})')
        return '\n'.join(lines)
