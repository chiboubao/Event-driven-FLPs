"""
The three families of methods at equal time: PPO, simulated annealing (SA) and the MILP with Gurobi and HiGHS.

  python -m experiments.analyse.equal_time       -> results/tables/equal_time.txt and equal_time.csv

SA has exactly the time of PPO. The solvers are read at the next whole second, which favours them. The scores of PPO and
SA use the mean cost of their 5 runs.
"""
import math

import numpy as np

from experiments.analyse.common import SCORE, Case, arguments, holm, paired_test, save_table, text_table
from flp.results import write_csv
from flp.settings import CHANGES, EPISODES, SIZES

METHODS = {'ppo': 'PPO', 'sa': 'SA', 'gurobi': 'Gurobi', 'highs': 'HiGHS'}
STARTS = {'current': 'PPO AND SA START FROM THEIR LAYOUT IN PLACE', 'default': 'PPO AND SA START FROM THE DEFAULT LAYOUT'}


def shares(ppo, sa):
    """Share of the pairs (change, run) in which SA is cheaper than PPO, as cheap, or dearer, in %."""
    gap, tolerance = sa - ppo, 1e-6 * np.maximum(1, ppo)
    return dict(sa_cheaper=100 * (gap < -tolerance).mean(), equal=100 * (np.abs(gap) <= tolerance).mean(),
                ppo_cheaper=100 * (gap > tolerance).mean())


def compare(case, n, change, start, k):
    """One line of the csv file."""
    ppo, sa = case.table('ppo', start, k, 'cost'), case.table('sa', start, k, 'cost')
    seconds = case.table('ppo', start, k, 'seconds').mean()
    cost = dict(ppo=ppo.mean(axis=1), sa=sa.mean(axis=1))
    for solver in ('gurobi', 'highs'):
        cost[solver] = case.solver_cost(solver, math.ceil(seconds))
    changed = {m: case.table(m, start, k, 'changed').mean(axis=1) for m in ('ppo', 'sa')}
    row = dict(workstations=n, change=change, start=start, episodes=k, seconds_ppo=seconds)
    row['seconds_sa'] = case.table('sa', start, k, 'seconds').mean()
    row.update({f'score_{m}': case.score(c) for m, c in cost.items()})
    row.update({f'extra_cost_{m}': case.extra(c) for m, c in cost.items()})
    row.update({f'changed_{m}': c.mean() for m, c in changed.items()})
    row.update(shares(ppo, sa))
    for name, difference in (('score', case.scores(cost['sa']) - case.scores(cost['ppo'])), ('changed', changed['sa'] - changed['ppo'])):
        row.update({f'{name}_difference_{key}': v for key, v in paired_test(case.names, difference).items()})
    return row


def difference(row, name):
    """Three columns of a table: SA - PPO, its interval and p."""
    d = {k: row[f'{name}_difference_{k}'] for k in ('mean', 'low', 'high', 'holm')}
    return [f"{d['mean']:+.1f}", f"[{d['low']:+.1f}, {d['high']:+.1f}]", '<0.001' if d['holm'] < 0.001 else f"{d['holm']:.3f}"]


def main(results):
    rows = []
    for n in SIZES:
        for change in CHANGES:
            case = Case(results, change, n)
            rows += [compare(case, n, change, start, k) for start in STARTS for k in EPISODES]
    for start in STARTS:                                   # p corrected for the 18 comparisons of a table
        chosen = [r for r in rows if r['start'] == start]
        for name in ('score', 'changed'):
            for r, p in zip(chosen, holm([r[f'{name}_difference_p'] for r in chosen])):
                r[f'{name}_difference_holm'] = p
    write_csv(results / 'tables' / 'equal_time.csv',
              [{k: round(float(v), 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows])

    lines = ['THE THREE FAMILIES AT EQUAL TIME   (made by experiments/analyse/equal_time.py)', '', SCORE,
             'K: episodes of PPO; SA has exactly the time of PPO; the solvers are read at the next whole second',
             'extra: total cost above that of the reference (negative = cheaper)',
             'changed: workstations whose site, corner or shape changed, per demand change',
             'SA - PPO: mean over the 75 scenarios, 95% interval, and Wilcoxon signed-rank test corrected for the 18 comparisons (Holm)',
             'SA is cheaper / equal / dearer: share of the 1,500 pairs (300 changes x 5 runs)']
    for start, title in STARTS.items():
        chosen = [r for r in rows if r['start'] == start]
        name = lambda r: [f"{r['workstations']} {r['change']}", r['episodes'], f"{r['seconds_ppo']:.2f} s"]
        lines += ['', '', title, '']
        lines += text_table(
            ['case', 'K', 'time', *(f'score {m}' for m in METHODS.values()), *(f'extra {m}' for m in METHODS.values())],
            [[*name(r), *(f"{r[f'score_{m}']:.1f}" for m in METHODS), *(f"{r[f'extra_cost_{m}']:+.1f}%" for m in METHODS)] for r in chosen])
        lines += ['']
        lines += text_table(
            ['case', 'K', 'time', 'score SA - PPO', '95% interval', 'p', 'SA is cheaper / equal / dearer'],
            [[*name(r), *difference(r, 'score'), f"{r['sa_cheaper']:.0f} / {r['equal']:.0f} / {r['ppo_cheaper']:.0f} %"] for r in chosen])
        lines += ['']
        lines += text_table(
            ['case', 'K', 'time', 'changed PPO', 'changed SA', 'changed SA - PPO', '95% interval', 'p'],
            [[*name(r), f"{r['changed_ppo']:.1f}", f"{r['changed_sa']:.1f}", *difference(r, 'changed')] for r in chosen])
    save_table(results, 'equal_time', lines)


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
