"""
How often do PPO and simulated annealing (SA) find the optimum, when Gurobi has proven it? And how far are they from it?

  python -m experiments.analyse.optimum       -> results/tables/optimum.txt and optimum.csv

5 runs for each demand change, from the layout in place. SA has exactly the time of PPO. The scores of the changes with a proven
optimum are separated from those of the other changes, whose reference may be dearer than the optimum.
"""
import numpy as np

from experiments.analyse.common import Case, arguments, save_table, text_table
from flp.results import write_csv
from flp.settings import CHANGES, EPISODES, SIZES

METHODS = {'ppo': 'PPO', 'sa': 'SA'}


def main(results):
    rows = []
    for n in SIZES:
        for change in CHANGES:
            case = Case(results, change, n)
            proven = np.array([e['status'] == 'optimal' for e in case.solution['gurobi']])
            assert not any(e['status'] == 'optimal' and not p for e, p in zip(case.solution['highs'], proven))       # Gurobi proves all those of HiGHS
            best = case.reference[proven]
            for k in EPISODES:
                row = dict(workstations=n, change=change, proven=int(proven.sum()), episodes=k, seconds=case.table('ppo', 'current', k, 'seconds').mean())
                for method in METHODS:
                    cost = case.table(method, 'current', k, 'cost')[proven]
                    assert (cost >= best[:, None] - 1e-6).all()                    # never below a proven optimum
                    row[f'found_{method}'] = 100 * (cost <= best[:, None] + 1e-6).mean()
                    row[f'extra_cost_{method}'] = 100 * (cost.mean(axis=1).sum() / best.sum() - 1)
                    scores = case.scores(case.table(method, 'current', k, 'cost').mean(axis=1))
                    row[f'score_{method}'] = scores[proven].mean()
                    row[f'score_others_{method}'] = scores[~proven].mean() if not proven.all() else ''
                rows.append(row)
    write_csv(results / 'tables' / 'optimum.csv', [{k: round(float(v), 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
    save_table(results, 'optimum', [
        'HOW OFTEN IS A PROVEN OPTIMUM FOUND?   (made by experiments/analyse/optimum.py)', '',
        'proven: demand changes, out of 300, whose optimum is proven by Gurobi',
        'found: share of the runs (5 per change) that find the proven optimum',
        'score: 0 = default layout, 100 = optimum; extra: total cost above that of the optima. Changes with a proven optimum only',
        'others: score of the other changes, 100 = best layout of Gurobi after 15 minutes, which may be dearer than the optimum', '',
        *text_table(['case', 'proven', 'K', 'time', *(f'{x} {m}' for x in ('found by', 'score', 'extra', 'others') for m in METHODS.values())],
                    [[f"{r['workstations']} {r['change']}", r['proven'], r['episodes'], f"{r['seconds']:.2f} s", *(f"{r[f'found_{m}']:.0f}%" for m in METHODS),
                      *(f"{r[f'score_{m}']:.1f}" for m in METHODS), *(f"{r[f'extra_cost_{m}']:+.1f}%" for m in METHODS),
                      *('-' if r[f'score_others_{m}'] == '' else f"{r[f'score_others_{m}']:.1f}" for m in METHODS)] for r in rows])])


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
