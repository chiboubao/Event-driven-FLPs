"""
Demand scenarios: sequences of 5 product mixes, that is 4 unexpected changes. Files in data/:

  test_<FM|VM>_M<N>.json        25 scenarios per intensity. The three intensities and the two kinds of change start
                                from the same 25 product mixes, so that they can be compared in pairs
  validation_<FM|VM>_M<N>.json  8 per intensity, other random seed: used only for the choices about PPO

Each scenario: name, machines (N), event_type (FM or VM), intensity, products (one mix per period), demands (one matrix
per period). A period is named '<scenario>|<period>', with periods numbered from 0.
"""
import json

import numpy as np

from flp.problem.demand_changes import apply_change, demand_of, random_mix
from flp.settings import CHANGES, DATA, INTENSITIES, PERIODS


def make_scenarios(n, count, change, intensity, seed, prefix='', first_mixes=None):
    """`count` scenarios whose changes all have the same kind and intensity."""
    rng = np.random.default_rng(seed)
    scenarios = []
    for i in range(count):
        mixes = [[[list(r), q, c] for r, q, c in first_mixes[i]] if first_mixes is not None else random_mix(n, rng)]
        for _ in range(PERIODS - 1):
            mixes.append(apply_change(mixes[-1], n, rng, change, intensity))
        scenarios.append(dict(name=f'{prefix}M{n}_{change}_{intensity}_{i + 1:02d}', machines=n, event_type=change,
                              intensity=intensity, label=intensity, products=mixes,
                              demands=[demand_of(m, n).astype(int).tolist() for m in mixes]))
    return scenarios


def make_set(n, change, subset='test'):
    """All the scenarios of a file of data/, from their random seeds."""
    out = []
    if subset == 'test':
        rng = np.random.default_rng([20240, n])
        first = [random_mix(n, rng) for _ in range(25)]                # the same for every intensity and both kinds of change
        for i, intensity in enumerate(INTENSITIES):
            out += make_scenarios(n, 25, change, intensity, [20240, n, CHANGES.index(change), i + 1], first_mixes=first)
    else:
        for i, intensity in enumerate(INTENSITIES):
            out += make_scenarios(n, 8, change, intensity, 61000 + 1000 * n + 100 * CHANGES.index(change) + i, prefix='val_')
    return out


def load_set(n, change, subset='test', per_intensity=None):
    """[(index, scenario)] of a file of data/; per_intensity: only the first ones of each intensity."""
    with open(DATA / f'{subset}_{change}_M{n}.json') as f:
        scenarios = json.load(f)
    chosen, count = [], {}
    for index, s in enumerate(scenarios):
        count[s['intensity']] = count.get(s['intensity'], 0) + 1
        if per_intensity is None or count[s['intensity']] <= per_intensity:
            chosen.append((index, dict(s, demands=[np.array(d, dtype=float) for d in s['demands']])))
    return chosen


def period_demands(n, per_intensity=None):
    """{(change, period name): demand} for every test period of a size."""
    return {(change, f"{s['name']}|{p}"): d for change in CHANGES for _, s in load_set(n, change, per_intensity=per_intensity)
            for p, d in enumerate(s['demands'])}


def same_demands(n, per_intensity=None):
    """{first (change, period name): [every (change, period name) with this demand]}: the MILP solves each demand once."""
    groups = {}
    for name, demand in period_demands(n, per_intensity).items():
        groups.setdefault(np.asarray(demand, dtype=np.int64).tobytes(), []).append(name)
    return {names[0]: names for names in groups.values()}
