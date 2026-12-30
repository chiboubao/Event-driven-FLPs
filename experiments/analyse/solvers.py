"""
Gurobi against HiGHS on the same MILP: optima proven, times and costs, one line per different demand. With 4 workstations, the
optima are also compared with those found by listing every layout (experiments/test/test_enumeration.py).

  python -m experiments.analyse.solvers       -> results/tables/solvers.txt
"""
import numpy as np

from experiments.analyse.common import arguments, save_table, text_table
from flp.problem.scenarios import same_demands
from flp.results import enumeration_path, read_csv, solutions
from flp.settings import CHANGES, SIZES

EPS = 1e-6


def compare(results, n):
    """The lines of one size. In every pair of values, HiGHS comes first."""
    entries = {s: {c: solutions(results, s, c, n) for c in CHANGES} for s in ('highs', 'gurobi')}
    pairs = [[entries[s][change][name] for s in entries] for change, name in same_demands(n)]
    cost, bound, seconds = [np.array([[e[field] or 0.0 for e in p] for p in pairs]).T for field in ('cost', 'bound', 'seconds')]
    proven = np.array([[e['status'] == 'optimal' for e in p] for p in pairs]).T
    rows = [['optimum proven', *(f'{v.sum():,}' for v in proven)],
            ['mean seconds', *(f'{v.mean():,.1f}' for v in seconds)],
            ['median seconds', *(f'{np.median(v):,.1f}' for v in seconds)],
            ['total cost of the best layouts', *(f'{v.sum():,.0f}' for v in cost)],
            ['total of the lower bounds', *(f'{v.sum():,.0f}' for v in bound)]]
    lines = ['', '', f'{n} WORKSTATIONS', '', *text_table([f'{len(pairs)} different demands', 'HiGHS', 'Gurobi'], rows), '']

    both = proven.all(axis=0)
    ratio = seconds[0][both] / seconds[1][both]
    lines.append(f'proven by both ({both.sum()}): HiGHS time / Gurobi time, median {np.median(ratio):.1f}, '
                 f'from {ratio.min():.1f} to {ratio.max():.1f}')
    if not both.all():
        a, b = cost[:, ~both]
        lines.append(f'the {len(a)} others: Gurobi cheaper on {(b < a - EPS).sum()}, same cost on {(abs(a - b) <= EPS).sum()}, '
                     f'dearer on {(b > a + EPS).sum()}; total cost {100 * (b.sum() / a.sum() - 1):+.1f}%')
    wrong = (proven[0] & (cost[1] < cost[0] - EPS)) | (proven[1] & (cost[0] < cost[1] - EPS))
    lines.append(f'check: {wrong.sum()} demands where one solver is cheaper than an optimum proven by the other (must be 0)')
    if n == 4:
        listed = {(r['change'], r['demand']): float(r['cost']) for r in read_csv(enumeration_path(results))}
        same = sum(proven[:, i].all() and abs(cost[:, i] - listed[first]).max() <= EPS for i, first in enumerate(same_demands(n)))
        lines.append(f'check: {same} demands out of {len(pairs)} where both optima are the lowest cost of all the layouts, listed one by one')
    return lines


def main(results):
    lines = ['GUROBI AGAINST HiGHS ON THE SAME MILP   (made by experiments/analyse/solvers.py)', '',
             '15 minutes at most and 1 thread per demand, 4 demands at a time, same computer']
    for n in SIZES:
        lines += compare(results, n)
    save_table(results, 'solvers', lines)


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
