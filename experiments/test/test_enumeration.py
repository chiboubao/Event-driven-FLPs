"""
The optimum of every test demand with 4 workstations, by listing the 480,000 canonical layouts. It uses no solver, so it checks the MILP.

  python -m experiments.test.test_enumeration                    the 619 different demands (a few minutes)
  python -m experiments.test.test_enumeration --scenarios 1      a small test

Writes <out>/results/raw/enumeration_M4.csv, one line per different demand. experiments/analyse/solvers.py compares these optima
with those of HiGHS and Gurobi.
"""
import argparse
from pathlib import Path

from flp.methods.enumeration import optimum
from flp.problem.environment import FLPEnv
from flp.problem.scenarios import period_demands, same_demands
from flp.results import enumeration_path, write_csv
from flp.runner import run_jobs
from flp.settings import JOBS, RUNS

N = 4


def optima(part, parts, per_intensity=None):
    """[(change, period name, cost, layout), ...] for one part of the demands, one demand out of `parts`."""
    env, demands = FLPEnv(N, lookahead=False), period_demands(N, per_intensity)
    found = []
    for first in list(same_demands(N, per_intensity))[part::parts]:
        cost, layout = optimum(env, demands[first])
        found.append((*first, cost, ' '.join(map(str, layout))))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scenarios', type=int, help='only the first scenarios of each intensity (default: all 25)')
    parser.add_argument('--out', type=Path, default=RUNS)
    parser.add_argument('--jobs', type=int, default=JOBS)
    args = parser.parse_args()
    path = enumeration_path(args.out / 'results')
    if path.exists():
        return print(f'already done: {path}')
    parts = [(i, args.jobs, args.scenarios) for i in range(args.jobs)]
    found = {(change, name): (cost, layout) for _, part in run_jobs(optima, parts, args.jobs, lambda c: f'part {c[0] + 1}') for change, name, cost, layout in part}
    write_csv(path, [dict(change=first[0], demand=first[1], cost=found[first][0], layout=found[first][1]) for first in same_demands(N, args.scenarios)])
    print(f'{len(found)} demands, saved in {path}')


if __name__ == '__main__':
    main()
