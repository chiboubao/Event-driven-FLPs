"""
The three methods on one unexpected demand change, at 9 workstations (about 1 minute).

  python example.py                    the MILP is solved by HiGHS, 30 seconds at most
  python example.py --solver gurobi    needs a Gurobi licence

Prints the cost and the time of each method, and plots the layouts with their trips in runs/example.png. This is one example:
the means over the 300 demand changes of the test are in results/tables/equal_time.txt.
"""
import argparse
import json
import time

import torch

from flp.methods.milp.solvers import SOLVERS, solve_milp
from flp.methods.ppo.policy import load_policy, redesign
from flp.methods.simulated_annealing import simulated_annealing
from flp.plotting import plot_layout, plt, save_figure, trip_width
from flp.problem.environment import FLPEnv
from flp.problem.scenarios import load_set
from flp.settings import MODELS, POLICY, RUNS, case_name

N, CHANGE = 9, 'VM'                                        # 9 workstations, product mix change


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--solver', choices=list(SOLVERS), default='highs')
    solver = parser.parse_args().solver

    env = FLPEnv(N, episode_length=8 * N)
    policy, _ = load_policy(MODELS / 'ppo' / case_name(POLICY, N, 0) / 'model.pt')
    with open(MODELS / 'simulated_annealing' / f'{CHANGE}_M{N}.json') as f:
        temperatures = json.load(f)['current']
    scenario = load_set(N, CHANGE)[26][1]                  # a scenario of medium intensity
    first, second = scenario['demands'][:2]
    torch.manual_seed(0)

    # the layout in place, designed for the first demand; then the demand changes
    _, in_place = redesign(policy, env, first, episodes=16)
    env.set_demand(second)
    results = {'layout in place': (env.cost_of(in_place), in_place, 0.0)}

    begin = time.perf_counter()
    cost, layout = redesign(policy, env, second, episodes=16, start=in_place)
    seconds = time.perf_counter() - begin
    results['PPO, 16 episodes'] = cost, layout, seconds

    cost, layout, _ = simulated_annealing(env, second, **temperatures, seconds=seconds, start=in_place)
    results['simulated annealing'] = cost, layout, seconds

    r = solve_milp(env, second, solver, time_limit=30)
    results[f'MILP, {solver}'] = r['cost'], r['layout'], r['seconds']

    print(f"\nscenario {scenario['name']}, first demand change\n\n{'':<22}{'cost':>8}{'time':>10}{'workstations changed':>24}")
    for name, (cost, layout, seconds) in results.items():
        print(f'{name:<22}{cost:>8.0f}{seconds:>8.2f} s{env.count_changes(in_place, layout)[1]:>24}')
    # the trips on the aisles: the area of the lines is the cost
    fig, axes = plt.subplots(2, 2, figsize=(9, 9.4))
    scale = trip_width([(second, layout) for _, layout, _ in results.values()], env)
    for ax, (name, (cost, layout, _)) in zip(axes.flat, results.items()):
        plot_layout(ax, env, layout, f'{name}: cost {cost:.0f}', scale=scale)
    save_figure(fig, RUNS / 'example.png')
    print(f"\nlayouts plotted in {RUNS / 'example.png'}")


if __name__ == '__main__':
    main()
