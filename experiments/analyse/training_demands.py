"""
Which demands of the test did the policies meet during their training?

  python -m experiments.analyse.training_demands       -> results/tables/training_demands.txt and training_demands.csv (about 30 seconds)

The demands of a training depend only on the random seeds of its workshops, not on the moves of the policy. They are therefore made
again here with the training environment, without any training, and compared with the demands of the 75 test scenarios of each kind.
"""
import numpy as np

from experiments.analyse.common import arguments, save_table, text_table
from flp.problem.demand_changes import DemandChangeEnv
from flp.problem.scenarios import period_demands
from flp.results import write_csv
from flp.runner import run_jobs
from flp.settings import POLICY, PPO, SEEDS, SIZES, TRAINING_STEPS, episode_length


def key(demand):
    return np.asarray(demand, dtype=np.int64).tobytes()


def episodes_per_workshop(n):
    """Episodes started by each of the workshops that a training plays side by side."""
    updates = TRAINING_STEPS[n] // (PPO['n_envs'] * PPO['n_steps'])
    moves = updates * PPO['n_steps']
    return moves // episode_length(n) + (moves % episode_length(n) > 0)


def demands_met(n, seed):
    """The test demands met by one training, once for each episode with one of them."""
    test, met = {key(d) for d in period_demands(n).values()}, []
    for i in range(PPO['n_envs']):
        env = DemandChangeEnv(n, POLICY, episode_length=episode_length(n), lookahead=False, seed=seed * 1000 + i)     # seeds of training.py
        for _ in range(episodes_per_workshop(n)):
            env.reset()
            if key(env.demand) in test:
                met.append(key(env.demand))
    return met


def main(results):
    rows = []
    for (n, seed), met in run_jobs(demands_met, [(n, seed) for n in reversed(SIZES) for seed in SEEDS], label=lambda c: f'{c[0]} workstations, trained model {c[1]}'):
        rows.append(dict(workstations=n, seed=seed, episodes=episodes_per_workshop(n) * PPO['n_envs'],
                         test_demands=len({key(d) for d in period_demands(n).values()}), met=len(set(met)), episodes_with_one=len(met)))
    rows.sort(key=lambda r: (r['workstations'], r['seed']))
    write_csv(results / 'tables' / 'training_demands.csv', rows)
    save_table(results, 'training_demands', [
        'TEST DEMANDS MET DURING THE TRAININGS   (made by experiments/analyse/training_demands.py)', '',
        f'the {len(SEEDS)} policies of each size trained on {POLICY}; each episode of a training has its own random demand', '',
        *text_table(['workstations', 'trained model', 'episodes', 'different test demands', 'met in training', 'episodes with one'],
                    [[r['workstations'], r['seed'], f"{r['episodes']:,}", r['test_demands'], r['met'], r['episodes_with_one']] for r in rows], left=2)])


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
