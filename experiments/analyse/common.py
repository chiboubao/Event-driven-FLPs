"""
Measures shared by the analyses. They use the demand changes only (periods 2 to 5 of the 75 test scenarios: 300 changes
per case), always in the same order.

  score        100 x (default - cost) / (default - reference), mean over the changes. default = cost of the default
               layout, reference = best cost found by Gurobi in 15 minutes. Above 100: cheaper than this reference
  extra cost   100 x (total cost / total reference cost - 1), in %
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import t as student
from scipy.stats import wilcoxon

from flp.results import ppo_and_sa, progress, solutions
from flp.settings import RESULTS, TIME_LIMIT

SOLVERS = {'gurobi': 'Gurobi', 'highs': 'HiGHS'}
SCORE = 'score: 0 = default layout, 100 = best layout of Gurobi after 15 minutes; mean over 300 demand changes'


class Case:
    """The stored results of one kind of change and one size."""

    def __init__(self, results, change, n):
        self.runs, default = ppo_and_sa(results, change, n)
        self.names = sorted(default)
        self.default = np.array([default[k] for k in self.names])
        self.solution = {s: [solutions(results, s, change, n)[k] for k in self.names] for s in SOLVERS}
        steps = {s: progress(results, s, n) for s in SOLVERS}
        self.steps = {s: [steps[s][change, k] for k in self.names] for s in SOLVERS}
        self.reference = np.array([e['cost'] for e in self.solution['gurobi']])
        assert (self.default > self.reference).all()

    def table(self, method, start, episodes, field):
        """Array (changes x trained models) of 'cost', 'seconds' or 'changed'. method: 'ppo' or 'sa'."""
        runs = self.runs[method, start, episodes]
        return np.array([[r[field] for r in runs[k]] for k in self.names])

    def solver_cost(self, solver, second):
        """Cost of the best layout known by the solver after this time; the default layout until it has a better one."""
        return np.array([min([c for t, c in steps if t <= second] + [default])
                         for steps, default in zip(self.steps[solver], self.default)])

    def seconds_to_equal(self, solver, cost):
        """
        cost: array (changes x trained models). For each value, the time at which the solver has a layout that costs no
        more; infinite if it never has one.
        """
        def first(steps, c):
            return next((min(t, TIME_LIMIT) for t, best in steps if best <= c + 1e-6 * max(1.0, c)), np.inf)
        return np.array([[first(steps, c) for c in row] for steps, row in zip(self.steps[solver], cost)])

    def scores(self, cost):
        """One score per change."""
        return 100 * (self.default - cost) / (self.default - self.reference)

    def score(self, cost):
        return float(self.scores(cost).mean())

    def extra(self, cost):
        return 100 * (float(np.sum(cost)) / float(self.reference.sum()) - 1)


# ------------------------------------------------------------------------------------------ statistics
def paired_test(names, difference):
    """
    Mean of a difference between two methods (one value per demand change), its 95% interval, and p (Wilcoxon signed-rank
    test). The unit is the scenario (75), because the 4 changes of one scenario are not independent.
    """
    scenario = np.array([name.split('|')[0] for name in names])
    means = np.array([difference[scenario == s].mean() for s in dict.fromkeys(scenario)])
    half = student.ppf(0.975, len(means) - 1) * means.std(ddof=1) / np.sqrt(len(means))
    p = wilcoxon(np.round(means, 9)).pvalue                # rounded, so that equal differences are seen as equal
    return dict(mean=means.mean(), low=means.mean() - half, high=means.mean() + half, p=p)


def holm(p):
    """The p of several comparisons, corrected for their number (Holm), in the same order."""
    p, order = np.asarray(p, dtype=float), np.argsort(p)
    corrected = np.empty(len(p))
    corrected[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return corrected.tolist()


# ------------------------------------------------------------------------------------ options and tables
def arguments(description):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', type=Path, default=RESULTS, help='folder with raw/ (default: the results of the paper)')
    return parser


def text_table(columns, rows, left=1):
    """The lines of a table. The first `left` columns are aligned on the left, the others on the right."""
    rows = [[str(x) for x in row] for row in rows]
    widths = [max(len(row[i]) for row in [columns, *rows]) for i in range(len(columns))]

    def line(row):
        return '  '.join(x.ljust(w) if i < left else x.rjust(w) for i, (x, w) in enumerate(zip(row, widths))).rstrip()
    return [line(columns), line(['-' * w for w in widths]), *map(line, rows)]


def save_table(results, name, lines):
    path = results / 'tables' / f'{name}.txt'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print('\n'.join(lines))
