"""
Choice of the clipping ratio of PPO: 0.1, 0.2 or 0.3. Done once, before the trainings, on the validation scenarios.

  python -m experiments.train.calibrate_ppo                                          9 trainings, then their test (about 1 hour)
  python -m experiments.train.calibrate_ppo --steps 8192 --seeds 0 --scenarios 1     a quick look (30 seconds)

9 workstations, VM changes, 3 seeds per value, 1.5 million steps. Score of a period = 100 x (default - cost) /
(default - reference); the reference is a long simulated annealing (data/validation_reference_VM_M9.json). The value with
the best mean score, best of 16 episodes, is chosen. Writes <out>/results/raw/ppo_calibration.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.train.train_ppo import train_case
from flp.methods.ppo.policy import load_policy, redesign
from flp.problem.environment import FLPEnv
from flp.problem.scenarios import load_set
from flp.runner import run_jobs
from flp.settings import CALIBRATION, DATA, JOBS, RUNS, case_name

N, CHANGE = CALIBRATION['workstations'], CALIBRATION['change']


def validation_score(folder, seed, per_intensity=None):
    """Mean score over the demand changes of the validation scenarios."""
    torch.set_num_threads(1)
    model, config = load_policy(folder / 'model.pt')
    env = FLPEnv(N, episode_length=config['episode_length'])
    with open(DATA / f'validation_reference_{case_name(CHANGE, N)}.json') as f:
        reference = json.load(f)
    torch.manual_seed(seed)
    scores = []
    for _, s in load_set(N, CHANGE, 'validation', per_intensity):
        layout = None
        for period, demand in enumerate(s['demands']):
            name = f"{s['name']}|{period}"
            env.clear_cache()
            cost, layout = redesign(model, env, demand, 16, layout, name, no_return=False)     # done before this rule was added
            if period > 0:
                ref = reference[name]
                scores.append(100 * (ref['default'] - cost) / max(ref['default'] - ref['reference'], 1e-9))
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--steps', type=int, default=CALIBRATION['steps'])
    parser.add_argument('--seeds', type=int, nargs='+', default=list(CALIBRATION['seeds']))
    parser.add_argument('--scenarios', type=int, help='only the first validation scenarios of each intensity (default: all 8)')
    parser.add_argument('--out', type=Path, default=RUNS)
    parser.add_argument('--jobs', type=int, default=JOBS)
    args = parser.parse_args()
    folder = lambda clip, seed: args.out / 'models' / 'ppo_calibration' / f'clip{clip:g}_seed{seed}'
    cases = [(clip, seed) for clip in CALIBRATION['clips'] for seed in args.seeds]
    todo = [(folder(*c), N, CHANGE, c[1], args.steps, c[0]) for c in cases if not (folder(*c) / 'model.pt').exists()]
    for _ in run_jobs(train_case, todo, args.jobs, lambda c: c[0].name):
        pass
    scores = {case[0].name: score for case, score in run_jobs(validation_score, [(folder(*c), c[1], args.scenarios) for c in cases], args.jobs,
                                                              lambda c: f'validation of {c[0].name}')}
    table = {f'{clip:g}': [scores[folder(clip, s).name] for s in args.seeds] for clip in CALIBRATION['clips']}
    chosen = max(table, key=lambda c: np.mean(table[c]))
    path = args.out / 'results' / 'raw' / 'ppo_calibration.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(dict(workstations=N, change=CHANGE, score_of_each_seed=table, chosen=float(chosen)), f, indent=1)
    for clip, values in table.items():
        print(f'clipping ratio {clip}: {np.mean(values):.2f}  ({", ".join(f"{v:.2f}" for v in values)})')
    print(f'chosen: {chosen}')


if __name__ == '__main__':
    main()
