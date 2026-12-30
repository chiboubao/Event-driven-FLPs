"""
Train the PPO policies: one per kind of change, workshop size and random seed (30 in the paper).

  python -m experiments.train.train_ppo                                              all of them (about 6.5 hours)
  python -m experiments.train.train_ppo --workstations 9 --changes VM --seeds 0      one policy (about 30 minutes)
  python -m experiments.train.train_ppo --workstations 4 --changes FM --seeds 0 --steps 20000     a quick look

Writes <out>/models/ppo/<FM|VM>_M<N>_seed<s>/: model.pt, config.json, training_log.csv, training_curve.png.
"""
import json
import time

import torch

from flp.methods.ppo.policy import save_policy
from flp.methods.ppo.training import train
from flp.problem.demand_changes import DemandChangeEnv
from flp.runner import options, run_jobs
from flp.settings import CLIP, NETWORK, PPO, TRAINING_PERIODS, TRAINING_STEPS, TRAINING_THREADS, case_name, episode_length


def train_case(folder, n, change, seed, steps, clip):
    """One training, in its own process. Returns the minutes it took."""
    torch.set_num_threads(TRAINING_THREADS)
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(workstations=n, change=change, periods=TRAINING_PERIODS, episode_length=episode_length(n), **NETWORK,
                  training=dict(seed=seed, steps=steps, clip=clip, threads=TRAINING_THREADS, **PPO))
    make_env = lambda s: DemandChangeEnv(n, change, episode_length=config['episode_length'], seed=s)
    save = lambda model: save_policy(model, folder / 'model_in_training.pt', config)
    begin = time.time()
    model, log = train(make_env, steps, clip, seed, folder / 'training_log.csv', save, **PPO)
    save(model)
    with open(folder / 'config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)
    from flp.plotting import plot_training
    plot_training(log, folder / 'training_curve', f'{n} workstations, {change} changes, seed {seed}')
    (folder / 'model_in_training.pt').replace(folder / 'model.pt')           # model.pt exists only when the training is complete
    return (time.time() - begin) / 60


def main():
    parser = options(__doc__, seeds=True)
    parser.add_argument('--steps', type=int, help='training steps (default: those of the paper)')
    parser.add_argument('--clip', type=float, default=CLIP, help='clipping ratio')
    args = parser.parse_args()
    cases = [(args.out / 'models' / 'ppo' / case_name(change, n, seed), n, change, seed, args.steps or TRAINING_STEPS[n], args.clip)
             for n in sorted(args.workstations, reverse=True) for seed in args.seeds for change in args.changes]
    todo = [c for c in cases if not (c[0] / 'model.pt').exists()]
    print(f'{len(cases)} trainings, {len(cases) - len(todo)} already done')
    for case, minutes in run_jobs(train_case, todo, args.jobs, lambda c: c[0].name):
        print(f'    {case[0].name}: {minutes:.1f} minutes, saved in {case[0]}')


if __name__ == '__main__':
    main()
