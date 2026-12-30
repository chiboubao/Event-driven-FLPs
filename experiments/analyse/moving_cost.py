"""
Break-even moving cost: how much may it cost to change a workstation before keeping the old layout becomes better? No
method has a moving cost in its objective, so this is calculated afterwards from the stored layouts.

  python -m experiments.analyse.moving_cost       -> results/tables/moving_cost.txt and moving_cost.csv

Two strategies over the 4 changes of each scenario, from the same layout of period 1:
  redesign   the method gives a new layout at every demand change
  keep       the layout of period 1 stays in place
break-even = (travel cost of keep - travel cost of redesign) / workstations changed by redesign, in % of the mean travel
cost of one period with the kept layout. Below it, redesigning is cheaper in total.
"""
import numpy as np

from experiments.analyse.common import SOLVERS, arguments, save_table, text_table
from flp.problem.environment import FLPEnv
from flp.problem.scenarios import load_set
from flp.results import period_name, ppo_and_sa_path, read_csv, solutions, write_csv
from flp.settings import CHANGES, INTENSITIES, SEEDS, SIZES

EPISODES = 16                                # PPO: best of 16 episodes from the layout in place; SA: the same time
METHODS = {'ppo': 'PPO, best of 16', 'sa': 'SA, same time', **{s: f'MILP with {name}, 15 min' for s, name in SOLVERS.items()}}


def stored_layouts(results, method, change, n):
    """The layouts of each run, [{period name: layout}]: 5 runs of PPO or SA, 1 of a solver."""
    if method in SOLVERS:
        return [{name: np.array(e['layout']) for name, e in solutions(results, method, change, n).items()}]
    return [{period_name(r): np.array(r['layout'].split(), dtype=int) for r in read_csv(ppo_and_sa_path(results, change, n, seed))
             if (r['method'], r['start'], r['episodes']) == (method, 'current', str(EPISODES))} for seed in SEEDS]


def redesigns(results, method, change, n):
    """One line per run and demand change: (intensity, cost, cost of keep, workstations changed, moved to another site)."""
    env, runs, out = FLPEnv(n, lookahead=False), stored_layouts(results, method, change, n), []
    for _, s in load_set(n, change):
        for run in runs:
            layouts = [run[f"{s['name']}|{p}"] for p in range(len(s['demands']))]
            for p in range(1, len(layouts)):
                env.set_demand(s['demands'][p])
                sites, changed = env.count_changes(layouts[p - 1], layouts[p])
                out.append((s['intensity'], env.cost_of(layouts[p]), env.cost_of(layouts[0]), changed, sites))
    return out


def break_even(lines, intensity):
    chosen = [r[1:] for r in lines if intensity in ('all', r[0])]
    cost, keep, changed, sites = np.array(chosen, dtype=float).T
    return dict(saved=100 * (1 - cost.sum() / keep.sum()), changed=changed.mean(), sites=sites.mean(),
                break_even=100 * (keep.sum() - cost.sum()) / changed.sum() / keep.mean())


def main(results):
    rows = []
    for n in SIZES:
        for change in CHANGES:
            for method, name in METHODS.items():
                lines = redesigns(results, method, change, n)
                for intensity in ('all', *INTENSITIES):
                    values = {k: round(float(v), 4) for k, v in break_even(lines, intensity).items()}
                    rows.append(dict(workstations=n, change=change, method=name, intensity=intensity, **values))
    write_csv(results / 'tables' / 'moving_cost.csv', rows)
    save_table(results, 'moving_cost', [
        'BREAK-EVEN MOVING COST   (made by experiments/analyse/moving_cost.py)', '',
        'Redesign at every demand change, against keeping the layout of period 1, over the 4 changes of the 75 test scenarios',
        'saved: travel cost saved by redesigning, in % of the travel cost of the kept layout',
        'changed: workstations changed per demand change (site, corner or shape); sites: moved to another site',
        'break-even: redesigning is cheaper in total while changing one workstation costs less than this, in % of the travel',
        '            cost of one period with the kept layout', '',
        'The solvers do not see the layout in place, so they change more workstations than needed. Each method is compared',
        'with its own layout of period 1: compare the break-even of the methods, not their savings.', '',
        *text_table(['case', 'method', 'intensity', 'saved', 'changed', 'sites', 'break-even'],
                    [[f"{r['workstations']} {r['change']}", r['method'], r['intensity'], f"{r['saved']:.1f}%", f"{r['changed']:.2f}",
                      f"{r['sites']:.2f}", f"{r['break_even']:.1f}%"] for r in rows], left=3)])


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
