"""
Each PPO policy on both kinds of change: the one it was trained for, and the other one. Best of 16 episodes, from the
layout in place, with the same random draws as test_ppo_and_sa.py.

  python -m experiments.test.test_ppo_policies                                          everything (about 30 minutes)
  python -m experiments.test.test_ppo_policies --without-rule                           the same without the rule (30 minutes)
  python -m experiments.test.test_ppo_policies --workstations 4 --seeds 0               4 small cases (1 minute)

The rule: an episode never goes back to a layout that it has already visited. Computing times are not measured here, so
more jobs can run at a time.
Writes <out>/results/raw/ppo_policies/policy_<FM|VM>_on_<FM|VM>_M<N>_seed<s>.csv (ppo_policies_without_rule/ without the rule).
"""
from itertools import product

import torch

from experiments.test.test_ppo_and_sa import draws_of
from flp.methods.ppo.policy import load_policy, redesign
from flp.problem.environment import FLPEnv
from flp.problem.scenarios import load_set
from flp.results import ppo_policies_path, write_csv
from flp.runner import options, run_jobs
from flp.settings import CHANGES, case_name

EPISODES = 16


def run_case(path, models, n, policy, change, seed, per_intensity=None, rule=True):
    torch.set_num_threads(1)
    model, config = load_policy(models / 'ppo' / case_name(policy, n, seed) / 'model.pt')
    env = FLPEnv(n, episode_length=config['episode_length'])
    rows = []
    for index, s in load_set(n, change, per_intensity=per_intensity):
        layout = None
        for period, demand in enumerate(s['demands']):
            before = env.default_layout if layout is None else layout
            env.clear_cache()
            torch.manual_seed(draws_of(seed, EPISODES, index, period, 'current'))
            cost, layout = redesign(model, env, demand, EPISODES, layout, (s['name'], period), no_return=rule)
            sites, changed = env.count_changes(before, layout)
            rows.append(dict(scenario=s['name'], intensity=s['intensity'], period=period + 1, cost=cost,
                             default_cost=env.cost_of(env.default_layout), sites_changed=sites, workstations_changed=changed))
    write_csv(path, rows)


def main():
    parser = options(__doc__, seeds=True, models=True, jobs=8)
    parser.add_argument('--scenarios', type=int, help='only the first scenarios of each intensity (default: all 25)')
    parser.add_argument('--without-rule', action='store_true', help='an episode may go back to a layout already visited')
    args = parser.parse_args()
    rule, cases = not args.without_rule, []
    for n, change, policy, seed in product(sorted(args.workstations, reverse=True), args.changes, CHANGES, args.seeds):
        path = ppo_policies_path(args.out / 'results', policy, change, n, seed, rule)
        cases.append((path, args.models, n, policy, change, seed, args.scenarios, rule))
    todo = [c for c in cases if not c[0].exists()]
    print(f'{len(cases)} cases, {len(cases) - len(todo)} already done')
    for _ in run_jobs(run_case, todo, args.jobs, lambda c: c[0].stem):
        pass


if __name__ == '__main__':
    main()
