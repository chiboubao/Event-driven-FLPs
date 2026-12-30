"""
Two choices on the use of the PPO policies, made on the validation scenarios after the trainings and before the test:

  1. the rule of no return: an episode never goes back to a layout that it has already visited. 16 episodes with the rule are
     compared with 18 without it, which take about the same time;
  2. one policy for both kinds of change, trained on product mix changes (VM) or on quantity changes (FM).

  python -m experiments.train.validate_ppo                                                 everything (about 20 minutes)
  python -m experiments.train.validate_ppo --workstations 4 --seeds 0 --scenarios 1        a quick look (10 seconds)

Each redesign starts from the layout in place. A single episode without the rule is also played, to count its moves that go back
to a layout already visited. Computing times are not measured here, so more jobs can run at a time.
Writes <out>/results/raw/ppo_validation/<FM|VM>_M<N>_seed<s>.csv. The comparison is made by experiments/analyse/validation.py.
"""
import torch

from experiments.test.test_ppo_and_sa import draws_of
from flp.methods.ppo.policy import load_policy, redesign
from flp.problem.environment import FLPEnv
from flp.problem.scenarios import load_set
from flp.results import ppo_validation_path, write_csv
from flp.runner import options, run_jobs
from flp.settings import case_name

COMPARED = (('VM', 16, True), ('FM', 16, True), ('VM', 18, False), ('VM', 1, False))       # trained on, episodes, rule of no return


class CountingEnv(FLPEnv):
    """Counts the moves of an episode that go back to a layout already visited, or to one of its symmetric images."""

    def reset(self, *args, **kwargs):
        observation = super().reset(*args, **kwargs)
        self.visited, self.moves_back = {self.key(self.layout)}, 0
        return observation

    def step(self, action):
        result = super().step(action)
        key = self.key(self.layout)
        self.moves_back += key in self.visited
        self.visited.add(key)
        return result


def run_case(path, models, n, change, seed, per_intensity=None):
    torch.set_num_threads(1)
    rows = []
    for trained_on, episodes, rule in COMPARED:
        model, config = load_policy(models / 'ppo' / case_name(trained_on, n, seed) / 'model.pt')
        env = CountingEnv(n, episode_length=config['episode_length'])
        for index, s in load_set(n, change, 'validation', per_intensity):
            layout = None
            for period, demand in enumerate(s['demands']):
                env.clear_cache()
                torch.manual_seed(draws_of(seed, episodes, index, period, 'current'))
                cost, layout = redesign(model, env, demand, episodes, layout, (s['name'], period), no_return=rule)
                rows.append(dict(scenario=s['name'], intensity=s['intensity'], period=period + 1, trained_on=trained_on, episodes=episodes,
                                 rule=int(rule), cost=cost, default_cost=env.default_cost, moves=env.t if episodes == 1 else '',
                                 moves_back=env.moves_back if episodes == 1 else ''))
    write_csv(path, rows)


def main():
    parser = options(__doc__, seeds=True, models=True, jobs=8)
    parser.add_argument('--scenarios', type=int, help='only the first scenarios of each intensity (default: all 8)')
    args = parser.parse_args()
    cases = [(ppo_validation_path(args.out / 'results', change, n, seed), args.models, n, change, seed, args.scenarios)
             for n in sorted(args.workstations, reverse=True) for change in args.changes for seed in args.seeds]
    todo = [c for c in cases if not c[0].exists()]
    print(f'{len(cases)} cases, {len(cases) - len(todo)} already done')
    for _ in run_jobs(run_case, todo, args.jobs, lambda c: c[0].stem):
        pass


if __name__ == '__main__':
    main()
