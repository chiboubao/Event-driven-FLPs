"""
The size of the problem and of the MILP for each workshop.

  python -m experiments.analyse.sizes       -> results/tables/sizes.txt and sizes.csv

The size of the MILP depends on the demand only by its number of flows (pairs of workstations with trips). The model is therefore
built once for each number of flows met in the test, and the means are over all the different demands of the test.
"""
import math

import numpy as np

from experiments.analyse.common import arguments, save_table, text_table
from flp.methods.milp.model import build_model
from flp.problem.environment import CONFIGS_PER_SITE, FLPEnv
from flp.problem.scenarios import period_demands, same_demands
from flp.results import write_csv
from flp.settings import SIZES, episode_length


def measures(n):
    env, demands = FLPEnv(n, lookahead=False), period_demands(n)
    demands = [demands[first] for first in same_demands(n)]
    flows = [int((d > 0).sum()) for d in demands]
    models = {f: build_model(env, demands[flows.index(f)]) for f in sorted(set(flows))}
    mean = lambda size: float(np.mean([size(models[f]) for f in flows]))
    points = {len(np.unique(p)) for p in (env.pickup, env.delivery)}
    binary = {int(m.integer.sum()) for m in models.values()}
    assert len(points) == len(binary) == 1
    return {'layouts, one per family of 8': f'{math.factorial(n) * CONFIGS_PER_SITE ** n / len(env.symmetric):.1e}',
            'positions of a pickup point': points.pop(),
            'moves of PPO and simulated annealing': env.n_actions, 'moves in an episode of PPO': episode_length(n),
            'different demands of the test': len(demands), 'flows, mean': round(float(np.mean(flows)), 1), 'binary variables': binary.pop(),
            'all variables, mean': round(mean(lambda m: len(m.cost))), 'constraints, mean': round(mean(lambda m: m.matrix.shape[0]))}


def main(results):
    found = {n: measures(n) for n in SIZES}
    show = lambda v: f'{v:,}' if isinstance(v, int) else str(v)
    rows = [[name, *(found[n][name] for n in SIZES)] for name in found[SIZES[0]]]
    write_csv(results / 'tables' / 'sizes.csv', [dict(zip(['measure', *(f'workstations_{n}' for n in SIZES)], row)) for row in rows])
    save_table(results, 'sizes', ['SIZE OF THE PROBLEM AND OF THE MILP   (made by experiments/analyse/sizes.py)', '',
                                  *text_table(['workstations', *map(str, SIZES)], [[row[0], *map(show, row[1:])] for row in rows])])


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
