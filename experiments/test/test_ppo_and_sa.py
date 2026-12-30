"""
Test of PPO and simulated annealing (SA) at equal time, on the 75 test scenarios of each case. The main test of the paper.

  python -m experiments.test.test_ppo_and_sa                                               everything (about 9 hours)
  python -m experiments.test.test_ppo_and_sa --workstations 9 --changes VM --seeds 0       one case (about 30 minutes)
  python -m experiments.test.test_ppo_and_sa --workstations 9 --changes VM --seeds 0 --scenarios 1       1 minute

At each period:
  1. PPO redesigns the layout with the best of K = 1, 16 and 64 episodes;
  2. SA gets, for each K, exactly the time that PPO has just used.
Each method starts from its own previous layout (start = current) or from the default layout (start = default), and keeps
its own layout for the next period. Both use one thread of the same processor.

There is one PPO policy per workshop size, trained on product mix changes (--policy for the other one). An episode of PPO never
goes back to a layout that it has already visited.

Writes <out>/results/raw/ppo_and_sa/<FM|VM>_M<N>_seed<s>.csv, with the layout of each redesign. The costs of PPO do not depend on the computer (the random
draws are fixed); those of SA do, because it stops after a time.
"""
import json
import time

import numpy as np
import torch

from flp.methods.ppo.policy import load_policy, redesign
from flp.methods.simulated_annealing import simulated_annealing
from flp.problem.environment import FLPEnv
from flp.problem.scenarios import load_set
from flp.results import ppo_and_sa_path, write_csv
from flp.runner import options, run_jobs
from flp.settings import CHANGES, EPISODES, POLICY, case_name


def draws_of(seed, episodes, scenario, period, start):
    """Seed of the random draws of PPO for one redesign."""
    return 100000 * seed + 1000 * episodes + 10 * scenario + period + (500 if start == 'default' else 0)


def redesigns(models, policy, n, change, seed, scenarios):
    """
    The lines of the csv file for some scenarios: [(index in the file of data/, scenario), ...].
    policy: the kind of change on which PPO was trained; change: the one of the scenarios.
    """
    torch.set_num_threads(1)
    model, config = load_policy(models / 'ppo' / case_name(policy, n, seed) / 'model.pt')
    with open(models / 'simulated_annealing' / f'{case_name(change, n)}.json') as f:
        temperatures = json.load(f)
    env = FLPEnv(n, episode_length=config['episode_length'])

    first = scenarios[0][1]['demands'][0]                          # the first calls are slower: not measured
    redesign(model, env, first, 4)
    simulated_annealing(env, first, **temperatures['current'], seconds=0.05)

    rows = []
    for index, s in scenarios:
        in_place = {}                                              # (method, start, K) -> its layout
        for period, demand in enumerate(s['demands']):
            env.set_demand(demand)
            default_cost = env.cost_of(env.default_layout)

            def measure(method, start, episodes, solve):
                """Run solve(layout in place), add a line, and return the time used."""
                before = in_place.get((method, start, episodes), env.default_layout)
                env.clear_cache()
                begin = time.perf_counter()
                cost, layout, *iterations = solve(before if start == 'current' else None)
                seconds = time.perf_counter() - begin
                sites, changed = env.count_changes(before, layout)
                in_place[method, start, episodes] = layout
                rows.append(dict(scenario=s['name'], intensity=s['intensity'], period=period + 1, method=method, start=start,
                                 episodes=episodes, seconds=round(seconds, 6), cost=cost, default_cost=default_cost,
                                 sites_changed=sites, workstations_changed=changed, iterations=iterations[0] if iterations else '',
                                 layout=' '.join(map(str, layout))))
                return seconds

            name, sa_seed, used = (s['name'], period), 1000 * seed + 10 * index + period, {}
            for start in ('current', 'default'):
                for k in EPISODES:
                    torch.manual_seed(draws_of(seed, k, index, period, start))
                    used[start, k] = measure('ppo', start, k, lambda layout: redesign(model, env, demand, k, layout, name))
            for start in ('current', 'default'):
                for k in EPISODES:
                    measure('sa', start, k, lambda layout: simulated_annealing(
                        env, demand, **temperatures[start], seconds=used[start, k], start=layout, seed=sa_seed))
    return rows


def run_case(path, models, policy, n, change, seed, per_intensity=None):
    rows = redesigns(models, policy, n, change, seed, load_set(n, change, per_intensity=per_intensity))
    write_csv(path, rows)
    changes = [r for r in rows if r['period'] > 1 and r['start'] == 'current' and r['episodes'] == 16]
    return {m: float(np.mean([r['cost'] for r in changes if r['method'] == m])) for m in ('ppo', 'sa')}


def main():
    parser = options(__doc__, seeds=True, models=True)
    parser.add_argument('--scenarios', type=int, help='only the first scenarios of each intensity (default: all 25)')
    parser.add_argument('--policy', choices=CHANGES, default=POLICY, help='kind of change on which PPO was trained (default: %(default)s)')
    args = parser.parse_args()
    cases = [(ppo_and_sa_path(args.out / 'results', change, n, seed), args.models, args.policy, n, change, seed, args.scenarios)
             for n in sorted(args.workstations, reverse=True) for change in args.changes for seed in args.seeds]
    todo = [c for c in cases if not c[0].exists()]
    print(f'{len(cases)} cases, {len(cases) - len(todo)} already done')
    for _, cost in run_jobs(run_case, todo, args.jobs, lambda c: c[0].stem):
        print(f"    mean cost after a demand change, 16 episodes and equal time: PPO {cost['ppo']:.1f}, SA {cost['sa']:.1f}")


if __name__ == '__main__':
    main()
