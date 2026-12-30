"""
The methods of the paper on the demands of two earlier papers, with 4 workstations: the five demands of Chiboub et al. (2025), CIE 52,
Table 3a. The fourth one is also the demand of Chiboub et al. (2025), Manufacturing Letters 46, Fig. 2.

  python -m experiments.analyse.earlier_demands       -> results/tables/earlier_demands.txt and earlier_demands.csv

Optimum: every layout is listed. Simulated annealing (SA): 10 runs of 31,000 layouts, as many as it tries in the time of 64 episodes
of PPO (0.24 s), with the temperatures chosen for product mix changes. PPO: 64 episodes with each of the 5 trained models. Both start
from the default layout. With the starting layout of these papers, the cost function of this repository gives their initial costs
for the first four demands: 720, 1060, 1280 and 1080.
"""
import json
from pathlib import Path

import numpy as np
import torch

from experiments.analyse.common import arguments, save_table, text_table
from flp.methods.enumeration import optimum
from flp.methods.ppo.policy import load_policy, redesign
from flp.methods.simulated_annealing import simulated_annealing
from flp.problem.environment import FLPEnv
from flp.results import write_csv
from flp.settings import MODELS, POLICY, SEEDS, case_name

DEMANDS = {'T1': [[0, 20, 0, 30], [0, 0, 20, 0], [0, 0, 0, 20], [30, 0, 0, 0]],
           'T2': [[0, 0, 40, 0], [0, 0, 10, 10], [40, 0, 0, 0], [0, 0, 0, 0]],
           'T3': [[0, 20, 0, 10], [0, 0, 20, 40], [0, 0, 0, 20], [10, 0, 0, 0]],
           'T4': [[0, 0, 30, 0], [0, 0, 10, 20], [30, 0, 0, 0], [0, 20, 0, 0]],
           'T5': [[0, 3, 24, 2], [0, 0, 3, 23], [24, 0, 0, 3], [2, 8, 0, 0]]}
STARTING_POINTS = ((0, 7), (0, 8)), ((6, 8), (6, 7)), ((6, 5), (6, 4)), ((0, 4), (0, 5))        # P and D of W1 to W4 in these papers
LAYOUTS, RUNS, EPISODES = 31_000, 10, 64


def main(results, models=MODELS):
    torch.set_num_threads(1)
    with open(models / 'simulated_annealing' / f'{case_name(POLICY, 4)}.json') as f:
        temperatures = json.load(f)['default']
    policies = [load_policy(models / 'ppo' / case_name(POLICY, 4, seed) / 'model.pt') for seed in SEEDS]
    env = FLPEnv(4, episode_length=policies[0][1]['episode_length'])
    starting = np.array([next(c for c in range(20 * i, 20 * i + 20) if np.array_equal(env.xy[c], (*p, *d))) for i, (p, d) in enumerate(STARTING_POINTS)])
    rows = []
    for name, demand in DEMANDS.items():
        demand = np.array(demand, dtype=float)
        best, _ = optimum(env, demand)
        initial = env.cost_of(starting)
        sa = [simulated_annealing(env, demand, **temperatures, iterations=LAYOUTS, seed=run)[0] for run in range(RUNS)]
        ppo = []
        for seed, (model, _) in zip(SEEDS, policies):
            torch.manual_seed(seed)
            ppo.append(redesign(model, env, demand, EPISODES)[0])
        found = [sum(abs(c - best) < 1e-6 for c in costs) for costs in (sa, ppo)]
        rows.append(dict(demand=name, starting_layout=initial, optimum=best, runs_sa=len(sa), found_sa=found[0], worst_sa=max(sa),
                         runs_ppo=len(ppo), found_ppo=found[1], worst_ppo=max(ppo)))
    write_csv(results / 'tables' / 'earlier_demands.csv', rows)
    save_table(results, 'earlier_demands', [
        'DEMANDS OF TWO EARLIER PAPERS, 4 WORKSTATIONS   (made by experiments/analyse/earlier_demands.py)', '',
        f'SA: {RUNS} runs of {LAYOUTS:,} layouts; PPO: {EPISODES} episodes with each of the {len(SEEDS)} trained models; both from the default layout',
        'starting layout: cost of the starting layout of these papers', '',
        *text_table(['demand', 'starting layout', 'optimum', 'found by SA', 'worst run of SA', 'found by PPO', 'worst run of PPO'],
                    [[r['demand'], f"{r['starting_layout']:g}", f"{r['optimum']:g}", f"{r['found_sa']} of {r['runs_sa']}", f"{r['worst_sa']:g}",
                      f"{r['found_ppo']} of {r['runs_ppo']}", f"{r['worst_ppo']:g}"] for r in rows])])


if __name__ == '__main__':
    parser = arguments(__doc__)
    parser.add_argument('--models', type=Path, default=MODELS)
    args = parser.parse_args()
    main(args.results, args.models)
