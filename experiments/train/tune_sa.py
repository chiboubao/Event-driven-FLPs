"""
Choice of the temperatures of simulated annealing (start -> end), for each kind of change and workshop size.

  python -m experiments.train.tune_sa                                      all of them (about 3 hours)
  python -m experiments.train.tune_sa --workstations 4 --changes FM        one case (about 10 minutes)
  python -m experiments.train.tune_sa --workstations 4 --changes FM --scenarios 1 --runs 1          a quick look (1 minute)

The effort is meant to be fair to the heuristic: 23 pairs of temperatures, 18 tuning scenarios (never the test ones), 2
runs each. Every run gets the time that PPO needs for its best of 16 episodes on the same demand. Two choices are made:
from the layout in place ('current') and from the default layout ('default'). The temperatures of the paper were chosen
before PPO had its rule of no return and one policy per size. The time is therefore that of the policy of the same kind of
change without this rule: 0.08, 0.27 and 1.2 s on average with 4, 9 and 16 workstations, against 0.09, 0.27 and 1.3 s in
the test. Writes <out>/models/simulated_annealing/<FM|VM>_M<N>.json.
"""
import json
import time

import numpy as np
import torch

from flp.methods.ppo.policy import load_policy, redesign
from flp.methods.simulated_annealing import simulated_annealing
from flp.problem.environment import FLPEnv
from flp.problem.scenarios import make_scenarios
from flp.runner import options, run_jobs
from flp.settings import INTENSITIES, T_ENDS, T_STARTS, TUNING, case_name


def tuning_demands(n, change, per_intensity=None):
    """The demands of the 18 tuning scenarios, one list per scenario. per_intensity: only the first ones of each intensity."""
    scenarios = []
    for i, intensity in enumerate(INTENSITIES):
        scenarios += make_scenarios(n, per_intensity or TUNING['scenarios_per_intensity'], change, intensity,
                                    TUNING['seed'] + 10 * n + 5 * (change == 'FM') + i, prefix='tune_')
    return [[np.array(d, dtype=float) for d in s['demands']] for s in scenarios]


def tune_case(path, models, n, change, per_intensity=None, runs=TUNING['runs']):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model, config = load_policy(models / 'ppo' / case_name(change, n, 0) / 'model.pt')
    env = FLPEnv(n, episode_length=config['episode_length'])
    demands = tuning_demands(n, change, per_intensity)

    # the time of PPO and the cost of the default layout, for every demand
    seconds, default = {}, {}
    for s, sequence in enumerate(demands):
        layout = None
        for p, demand in enumerate(sequence):
            env.clear_cache()
            begin = time.perf_counter()
            _, layout = redesign(model, env, demand, TUNING['episodes'], layout, (s, p), no_return=False)
            seconds[s, p] = time.perf_counter() - begin
            env.set_demand(demand)
            default[s, p] = env.cost_of(env.default_layout)

    grid = []
    for start in ('current', 'default'):
        for t_start, t_end in [(a, b) for a in T_STARTS for b in T_ENDS if b <= a]:
            ratios = []
            for run in range(runs):
                for s, sequence in enumerate(demands):
                    layout = None
                    for p, demand in enumerate(sequence):
                        env.clear_cache()
                        in_place = layout if start == 'current' else None
                        cost, layout, _ = simulated_annealing(env, demand, t_start, t_end, seconds[s, p], start=in_place,
                                                              seed=1000 * run + s * len(sequence) + p)
                        ratios.append(cost / default[s, p])
            grid.append(dict(start=start, t_start=t_start, t_end=t_end, mean_cost_ratio=float(np.mean(ratios))))
    best = {}
    for start in ('current', 'default'):
        best[start] = min((g for g in grid if g['start'] == start), key=lambda g: g['mean_cost_ratio'])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(dict(workstations=n, change=change, **{k: dict(t_start=g['t_start'], t_end=g['t_end']) for k, g in best.items()},
                       mean_seconds_per_run=float(np.mean(list(seconds.values()))), grid=grid), f, indent=1)
    return best


def main():
    parser = options(__doc__, models=True)
    parser.add_argument('--scenarios', type=int, help='only the first tuning scenarios of each intensity (default: all 6)')
    parser.add_argument('--runs', type=int, default=TUNING['runs'], help='runs per demand (default: %(default)s)')
    args = parser.parse_args()
    cases = [(args.out / 'models' / 'simulated_annealing' / f'{case_name(change, n)}.json', args.models, n, change, args.scenarios, args.runs)
             for n in sorted(args.workstations, reverse=True) for change in args.changes]
    todo = [c for c in cases if not c[0].exists()]
    print(f'{len(cases)} cases, {len(cases) - len(todo)} already done')
    for _, best in run_jobs(tune_case, todo, args.jobs, lambda c: c[0].stem):
        print('    ' + ';  '.join(f"from the {k} layout: {g['t_start']:g} -> {g['t_end']:g}" for k, g in best.items()))


if __name__ == '__main__':
    main()
