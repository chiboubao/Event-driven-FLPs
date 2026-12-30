"""
The exact method on every test period: the MILP solved by HiGHS or by Gurobi, 15 minutes at most per demand.

  python -m experiments.test.test_milp --solver highs                                    everything (about 2.5 days)
  python -m experiments.test.test_milp --solver gurobi                                   everything (about 2 days)
  python -m experiments.test.test_milp --solver highs --workstations 4 --scenarios 1     a small test (1 minute)

Periods with the same demand are solved once. Finished demands are kept: the same command continues after an interruption.
Gurobi needs a licence (gurobi.lic in the user folder); a web licence also needs the internet during the whole run.

Writes <out>/results/raw/milp_<solver>/
  solutions_<FM|VM>_M<N>.json   for each period: cost of the best layout, bound, status ('optimal' or 'limit'), seconds, layout
  progress_M<N>.csv             the best cost over time, read in the logs of the solver
  logs/                         the logs (not in git)
"""
import json

from flp.methods.milp.progress import improvements
from flp.methods.milp.solvers import SOLVERS, solve_milp
from flp.problem.environment import FLPEnv
from flp.problem.scenarios import period_demands, same_demands
from flp.results import progress_path, solutions_path, write_csv, write_entries
from flp.runner import options, run_jobs
from flp.settings import CHANGES, TIME_LIMIT


def solve_case(solver, n, first, demand, time_limit, log_path):
    """One demand. Returns (entry of the solutions file, [(second, cost), ...])."""
    r = solve_milp(FLPEnv(n, lookahead=False), demand, solver, time_limit, str(log_path))
    if r['cost'] is None:
        return dict(cost=None, bound=r['bound'], status=r['status'], seconds=round(r['seconds'], 4), layout=None), []
    entry = dict(cost=r['cost'], bound=r['bound'], status=r['status'], seconds=round(r['seconds'], 4), layout=r['layout'].tolist())
    steps = [(min(t, time_limit), c) for t, c in improvements(solver, log_path)]
    if not steps or steps[-1][1] != r['cost']:             # the log does not show every layout (very short solves, last second)
        steps.append((round(min(r['seconds'], time_limit), 4), r['cost']))
    return entry, steps


def main():
    parser = options(__doc__)
    parser.add_argument('--solver', choices=list(SOLVERS), required=True)
    parser.add_argument('--scenarios', type=int, help='only the first scenarios of each intensity (default: all 25)')
    parser.add_argument('--time-limit', type=float, default=TIME_LIMIT, help='seconds per demand')
    args = parser.parse_args()
    results = args.out / 'results'
    logs = results / 'raw' / f'milp_{args.solver}' / 'logs'
    logs.mkdir(parents=True, exist_ok=True)

    for n in args.workstations:
        groups, demands = same_demands(n, args.scenarios), period_demands(n, args.scenarios)
        store = logs / f'finished_M{n}.json'                           # {'FM|<period name>': [entry, steps]}
        finished = json.loads(store.read_text()) if store.exists() else {}
        label = '|'.join
        todo = [(args.solver, n, first, demands[first], args.time_limit, logs / f"{'_'.join(first).replace('|', '_p')}.log")
                for first in groups if label(first) not in finished]
        print(f'{n} workstations: {len(groups)} different demands, {len(todo)} to solve', flush=True)
        for case, answer in run_jobs(solve_case, todo, args.jobs, lambda c: f'{args.solver}, {c[2][1]}'):
            finished[label(case[2])] = answer
            store.write_text(json.dumps(finished))
            print(f"    {answer[0]['status']}: cost {answer[0]['cost']}, {answer[0]['seconds']:.1f} s", flush=True)

        entries = {name: finished[label(first)][0] for first, names in groups.items() for name in names}
        for change in CHANGES:
            write_entries(solutions_path(results, args.solver, change, n), {k: entries[c, k] for c, k in demands if c == change})
        write_csv(progress_path(results, args.solver, n), [dict(change=first[0], demand=first[1], second=t, cost=c)
                                                           for first in groups for t, c in finished[label(first)][1]])


if __name__ == '__main__':
    main()
