"""
Reaction time: how long each solver needs to find a layout as cheap as that of PPO or of simulated annealing (SA).

  python -m experiments.analyse.reaction_time       -> results/tables/reaction_time.txt and reaction_time.csv

PPO and SA start from their layout in place, 5 runs each. For each change and each run, the time of a solver is the moment
its log shows a first layout that costs no more. The clock of the logs starts when the solver receives the model, which
favours the solvers. Gurobi writes whole seconds: '<1 s' is during the first second.
"""
import numpy as np

from experiments.analyse.common import SCORE, SOLVERS, Case, arguments, save_table, text_table
from flp.results import write_csv
from flp.settings import CHANGES, EPISODES, SIZES, TIME_LIMIT

METHODS = {'ppo': 'PPO', 'sa': 'SA'}
TIMES = (1, 5, 15, 60, 300, TIME_LIMIT)


def show(seconds):
    return 'never' if np.isinf(seconds) else '<1 s' if seconds < 1 else f'{seconds:.0f} s'


def compare(case, n, change):
    """Lines of the csv file for one case: one per method, K and solver."""
    totals = {s: [case.extra(case.solver_cost(s, t)) for t in range(TIME_LIMIT + 1)] for s in SOLVERS}
    rows = []
    for method, name in METHODS.items():
        for k in EPISODES:
            cost = case.table(method, 'current', k, 'cost')
            seconds = round(case.table(method, 'current', k, 'seconds').mean(), 4)
            score, extra = round(case.score(cost.mean(axis=1)), 3), case.extra(cost.mean(axis=1))
            for solver in SOLVERS:
                when = case.seconds_to_equal(solver, cost)
                # observed values and not interpolated ones, because some times are infinite
                q25, median, q75, q90 = [float(np.quantile(when, q, method='higher')) for q in (0.25, 0.5, 0.75, 0.9)]
                rows.append(dict(workstations=n, change=change, method=name, episodes=k, seconds=seconds, score=score,
                                 solver=SOLVERS[solver], q25=q25, median=median, q75=q75, q90=q90,
                                 never_percent=round(100 * np.isinf(when).mean(), 2),
                                 total_cost_equal_after=next((t for t, e in enumerate(totals[solver]) if e <= extra + 1e-6), np.inf)))
    return rows


def main(results):
    rows = []
    lines = ['REACTION TIME   (made by experiments/analyse/reaction_time.py)', '',
             'Time that each solver needs to find a layout as cheap as that of the method, over 300 demand changes x 5 runs',
             'never: share of the cases in which the solver has no layout as cheap after 15 minutes',
             'total cost: time after which the total cost of the 300 layouts of the solver is no more than that of the method', SCORE]
    for n in SIZES:
        for change in CHANGES:
            case = Case(results, change, n)
            new = compare(case, n, change)
            rows += new
            lines += ['', '', f'{n} WORKSTATIONS, {change}', '']
            lines += text_table(
                ['method', 'solver', 'time', 'score', '25%', 'median', '75%', '90%', 'never', 'total cost'],
                [[f"{r['method']}, {'' if r['method'] == 'PPO' else 'time of '}K = {r['episodes']}", r['solver'], f"{r['seconds']:.2f} s",
                  f"{r['score']:.1f}", *(show(r[q]) for q in ('q25', 'median', 'q75', 'q90')), f"{r['never_percent']:.1f}%",
                  show(r['total_cost_equal_after'])] for r in new], left=2)
            proven = {s: sum(e['status'] == 'optimal' for e in case.solution[s]) for s in SOLVERS}
            lines += ['']
            lines += text_table(['score of the solver after', *(f'{t} s' for t in TIMES), 'proven optimal'],
                                [[name, *(f'{case.score(case.solver_cost(s, t)):.1f}' for t in TIMES), f'{proven[s]} of {len(case.names)}']
                                 for s, name in SOLVERS.items()])
    save_table(results, 'reaction_time', lines)
    write_csv(results / 'tables' / 'reaction_time.csv', rows)


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
