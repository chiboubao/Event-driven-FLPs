"""
What do PPO and simulated annealing (SA) try during a redesign? A sample of the redesigns of test_ppo_and_sa is made again, to
count the different layouts that each method tries, and to measure the time that PPO spends in its network and in the estimated
savings of the possible moves.

  python -m experiments.test.test_search       (about 3 minutes)

Sample: each trained model redesigns 3 scenarios, one per intensity, and no two models have the same ones. This gives 60 demand
changes per case, with 16 and 64 episodes (16 only with 16 workstations). The layouts in place and the random draws are those of
the test, whose results are read in --results, so PPO must give the stored costs. SA stops after the number of iterations that it
did in the test, and no longer after a time, so its costs can differ a little.

Writes <out>/results/raw/search/<FM|VM>_M<N>_seed<s>.csv. Two layouts that are symmetric images of each other count as one.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.test.test_ppo_and_sa import draws_of
from flp.methods.ppo.policy import load_policy, redesign
from flp.methods.simulated_annealing import simulated_annealing
from flp.problem.environment import FLPEnv
from flp.problem.scenarios import load_set
from flp.results import ppo_and_sa_path, read_csv, search_path, write_csv
from flp.runner import options, run_jobs
from flp.settings import INTENSITIES, POLICY, RESULTS, case_name

EPISODES = {4: (16, 64), 9: (16, 64), 16: (16,)}


class RecordingEnv(FLPEnv):
    """Keeps the layouts met by the episodes of PPO (visited) and those whose cost is asked by SA (tried)."""

    def __init__(self, *args, **kwargs):
        self.visited, self.tried, self.savings_seconds = [], [], [0.0]           # shared by the copies that redesign() makes
        super().__init__(*args, **kwargs)

    def _evaluate(self):
        super()._evaluate()
        self.visited.append(self.layout)

    def cost_of(self, layout):
        self.tried.append(layout)
        return super().cost_of(layout)

    def savings(self):
        begin = time.perf_counter()
        values = super().savings()
        self.savings_seconds[0] += time.perf_counter() - begin
        return values

    def forget(self):
        self.visited.clear()
        self.tried.clear()
        self.savings_seconds[0] = 0.0

    def different(self, layouts):
        """How many of these layouts are different, up to symmetry."""
        keys = [self._key_parts[self._key_line + np.array(layouts[i:i + 20000])].sum(axis=1).min(axis=1) for i in range(0, len(layouts), 20000)]
        return len(np.unique(np.concatenate(keys)))


def run_case(path, results, models, n, change, seed):
    torch.set_num_threads(1)
    model, config = load_policy(models / 'ppo' / case_name(POLICY, n, seed) / 'model.pt')
    with open(models / 'simulated_annealing' / f'{case_name(change, n)}.json') as f:
        temperatures = json.load(f)['current']
    env = RecordingEnv(n, episode_length=config['episode_length'])
    stored = {(r['scenario'], int(r['period']), r['method'], int(r['episodes'])): r
              for r in read_csv(ppo_and_sa_path(results, change, n, seed)) if r['start'] == 'current'}

    network, in_network = model.policy, [0.0]

    def timed_network(*inputs):
        begin = time.perf_counter()
        output = network(*inputs)
        in_network[0] += time.perf_counter() - begin
        return output
    model.policy = timed_network

    scenarios = load_set(n, change)
    sample = [[x for x in scenarios if x[1]['intensity'] == i][seed] for i in INTENSITIES]
    redesign(model, env, sample[0][1]['demands'][0], 4)            # the first calls are slower: not measured
    rows = []
    for index, s in sample:
        for period in range(1, len(s['demands'])):
            for k in EPISODES[n]:
                demand, name = s['demands'][period], s['name']
                before, after = [{m: stored[name, p, m, k] for m in ('ppo', 'sa')} for p in (period, period + 1)]
                in_place = {m: np.array(r['layout'].split(), dtype=np.int64) for m, r in before.items()}

                env.clear_cache()
                env.forget()
                in_network[0] = 0.0
                torch.manual_seed(draws_of(seed, k, index, period, 'current'))
                begin = time.perf_counter()
                cost, _ = redesign(model, env, demand, k, in_place['ppo'], (name, period))
                seconds = time.perf_counter() - begin
                assert abs(cost - float(after['ppo']['cost'])) < 1e-6, f'{name}, period {period + 1}: another cost than in the test'
                row = dict(scenario=name, intensity=s['intensity'], period=period + 1, episodes=k, ppo_seconds=round(seconds, 6),
                           network_seconds=round(in_network[0], 6), savings_seconds=round(env.savings_seconds[0], 6),
                           ppo_moves=k * env.episode_length, ppo_different=env.different(env.visited))

                env.clear_cache()
                env.forget()
                iterations = int(after['sa']['iterations'])
                cost, *_ = simulated_annealing(env, demand, **temperatures, iterations=iterations, start=in_place['sa'], seed=1000 * seed + 10 * index + period)
                tried = env.tried[2:]                              # without the layout in place and the default layout
                assert len(tried) == iterations
                rows.append(dict(row, sa_tries=iterations, sa_different=env.different(tried), sa_cost=cost, sa_cost_in_the_test=float(after['sa']['cost'])))
    write_csv(path, rows)
    return len(rows)


def main():
    parser = options(__doc__, seeds=True, models=True)
    parser.add_argument('--results', type=Path, default=RESULTS, help='folder with the results of test_ppo_and_sa (default: those of the paper)')
    args = parser.parse_args()
    cases = [(search_path(args.out / 'results', change, n, seed), args.results, args.models, n, change, seed)
             for n in sorted(args.workstations, reverse=True) for change in args.changes for seed in args.seeds]
    todo = [c for c in cases if not c[0].exists()]
    print(f'{len(cases)} cases, {len(cases) - len(todo)} already done')
    for _, count in run_jobs(run_case, todo, args.jobs, lambda c: c[0].stem):
        print(f'    {count} redesigns, with the costs of the test for PPO')


if __name__ == '__main__':
    main()
