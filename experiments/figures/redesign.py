"""
Figure: one real redesign. The demand before and after a product mix change, the layout in place, and the layouts found by
the three methods, at 9 workstations.

  python -m experiments.figures.redesign       -> results/figures/redesign.png and .pdf (15 seconds)

The trips are on the aisles that they really use, so the area of the lines is the cost of the layout. The scenario is chosen by a
rule (see `candidates` and `layouts`). Every method starts from the same layout in place, the optimum for the first demand. Simulated
annealing has the number of iterations that it does in the time of PPO, so that the figure is the same on every computer.
"""
import json

import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.analyse.common import Case, arguments
from flp.methods.ppo.policy import load_policy, redesign
from flp.methods.simulated_annealing import simulated_annealing
from flp.plotting import CHANGED, EMPTY, INK, LOADED, STYLE, plot_demand, plot_layout, plt, save_figure, trip_width
from flp.problem.environment import FLPEnv
from flp.problem.scenarios import load_set
from flp.results import solutions
from flp.settings import MODELS, POLICY, case_name, episode_length

N, CHANGE, INTENSITY = 9, 'VM', 'medium'
ITERATIONS = 28_000                          # of simulated annealing in the time of 16 episodes, at 9 workstations


def candidates(results, env):
    """The first change of the scenarios of medium intensity whose two optima are proven, if the second one is positive."""
    best = solutions(results, 'gurobi', CHANGE, N)
    torch.set_num_threads(1)
    policy, _ = load_policy(MODELS / 'ppo' / case_name(POLICY, N, 0) / 'model.pt')
    with open(MODELS / 'simulated_annealing' / f'{CHANGE}_M{N}.json') as f:
        temperatures = json.load(f)['current']
    for _, s in load_set(N, CHANGE):
        first, second = best[f"{s['name']}|0"], best[f"{s['name']}|1"]
        if s['intensity'] == INTENSITY and first['status'] == second['status'] == 'optimal' and second['cost'] > 0:
            in_place, (before, after) = np.array(first['layout']), s['demands'][:2]
            torch.manual_seed(0)
            ppo, by_ppo = redesign(policy, env, after, 16, in_place)
            sa, by_sa, _ = simulated_annealing(env, after, **temperatures, iterations=ITERATIONS, start=in_place)
            yield dict(name=s['name'], before=before, after=after, in_place=in_place, extra=[100 * (cost / second['cost'] - 1) for cost in (ppo, sa)],
                       found={'PPO, 16 episodes': by_ppo, 'Simulated annealing': by_sa, 'Exact method (Gurobi)': np.array(second['layout'])})


def layouts(results):
    """
    (environment, demand before, demand after, layout in place, {method: layout}) of the chosen scenario: the candidate whose extra
    costs of PPO and simulated annealing, compared with the optimum, are the closest to their means over the test.
    """
    case, env = Case(results, CHANGE, N), FLPEnv(N, episode_length=episode_length(N))
    means = [case.extra(case.table(method, 'current', 16, 'cost').mean(axis=1)) for method in ('ppo', 'sa')]
    several = list(candidates(results, env))
    c = min(several, key=lambda c: sum(abs(x - m) for x, m in zip(c['extra'], means)))
    print(f"scenario {c['name']}, chosen among {len(several)}: extra cost {c['extra'][0]:.1f}% with PPO and {c['extra'][1]:.1f}% with simulated annealing "
          f'(means of the test: {means[0]:.1f}% and {means[1]:.1f}%)')
    return env, c['before'], c['after'], c['in_place'], c['found']


def as_in_place(env, in_place, layout):
    """The symmetric image of a layout that is the closest to the layout in place, and the workstations that change."""
    images = env.symmetric[:, layout]
    best = images[int(np.lexsort(((images != in_place).sum(1), (images // 20 != in_place // 20).sum(1)))[0])]
    return best, np.flatnonzero(best != in_place)


def main(results):
    env, before, after, in_place, found = layouts(results)
    with plt.rc_context({**STYLE, 'axes.grid': False}):
        fig, axes = plt.subplots(2, 3, figsize=(6.85, 5.35))
        fig.subplots_adjust(left=0.045, right=0.995, top=0.92, bottom=0.08, wspace=0.13, hspace=0.33)
        most = max(before.max(), after.max())
        plot_demand(axes[0][0], before, 'a  Demand before the change\ntrips from row to column', most)
        plot_demand(axes[0][1], after, 'b  Demand after the change\ntrips from row to column', most)
        found = {name: as_in_place(env, in_place, layout) for name, layout in found.items()}
        scale = trip_width([(after, in_place), *((after, layout) for layout, _ in found.values())], env)
        env.set_demand(before)
        cost_before = env.cost_of(in_place)
        env.set_demand(after)
        plot_layout(axes[0][2], env, in_place, f'c  Layout in place\ncost {env.cost_of(in_place):,.0f} ({cost_before:,.0f} before the change)', scale=scale)
        for ax, letter, (name, (layout, changed)) in zip(axes[1], 'def', found.items()):
            plot_layout(ax, env, layout, f'{letter}  {name}\ncost {env.cost_of(layout):,.0f}, {len(changed)} of {N} changed', changed, scale)
            print(f'{name}: cost {env.cost_of(layout):.0f}, {len(changed)} workstations changed')
        fig.legend(handles=[Patch(color=LOADED, label='loaded trips'), Patch(color=EMPTY, label='empty trips'),
                            Line2D([], [], marker='o', color=INK, linewidth=0, markersize=5, label='pickup point'),
                            Line2D([], [], marker='s', color=INK, markerfacecolor='white', linewidth=0, markersize=5, label='delivery point'),
                            Patch(facecolor=CHANGED, edgecolor='#c3c2b7', label='workstation changed')],
                   loc='lower center', ncol=5, fontsize=8, handlelength=1.4, columnspacing=1.8)
        save_figure(fig, results / 'figures' / 'redesign')


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
