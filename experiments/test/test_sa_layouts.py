"""
Simulated annealing (SA) with a number of layouts instead of a time. Two questions about the test at equal time:

  1. What if the cost of a layout were slow to calculate? SA tries as many layouts as PPO visits in 16 episodes: 640, 1,152 and
     2,048 with 4, 9 and 16 workstations. Its temperatures are chosen again for these numbers, among the pairs and on the
     scenarios of tune_sa.
  2. Why is SA ahead of PPO with 16 workstations and not with 9? In the same time, it tries 42 times as many layouts as PPO visits
     with 16 workstations, and 24 times with 9. Here, it tries 24 times as many with 16 workstations, with the temperatures of
     the test.

  python -m experiments.test.test_sa_layouts       (about 4 minutes)

Each redesign starts from the layout in place, as in the test. 5 runs for the first question, 1 for the second one, which is much
longer. Writes <out>/results/raw/sa_layouts/<FM|VM>_M<N>_x<1|24>.csv. The results do not depend on the speed of the computer.
"""
import json

import numpy as np

from experiments.train.tune_sa import tuning_demands
from flp.methods.simulated_annealing import simulated_annealing
from flp.problem.environment import FLPEnv
from flp.problem.scenarios import load_set
from flp.results import sa_layouts_path, write_csv
from flp.runner import options, run_jobs
from flp.settings import INTENSITIES, SEEDS, T_ENDS, T_STARTS, TUNING, case_name, episode_length

EPISODES = 16
RATIO_WITH_9 = 24                            # tries of SA / moves of PPO with 9 workstations: results/tables/search.txt


def series(env, demands, tries, temperatures, seed):
    """(cost, cost of the default layout) of the redesigns of one scenario, each from the layout of the previous one."""
    layout = None
    for period, demand in enumerate(demands):
        env.clear_cache()
        cost, layout, _ = simulated_annealing(env, demand, *temperatures, iterations=tries, start=layout, seed=seed + period)
        yield cost, env.cost_of(env.default_layout)


def tune(n, change, t_start):
    """[(mean cost in share of the default cost, pair of temperatures)] for the pairs that start at t_start."""
    env, demands, out = FLPEnv(n), tuning_demands(n, change), []
    for t_end in (t for t in T_ENDS if t <= t_start):
        ratios = [cost / default for run in range(TUNING['runs']) for s, d in enumerate(demands)
                  for cost, default in series(env, d, EPISODES * episode_length(n), (t_start, t_end), 1000 * run + s * len(d))]
        out.append((float(np.mean(ratios)), (t_start, t_end)))
    return out


def test(n, change, times, run, intensity, temperatures):
    """The lines of the csv file for one run on the test scenarios of one intensity."""
    env, rows, tries = FLPEnv(n), [], times * EPISODES * episode_length(n)
    for index, s in load_set(n, change):
        if s['intensity'] == intensity:
            for period, (cost, default) in enumerate(series(env, s['demands'], tries, temperatures, 1000 * run + 10 * index)):
                rows.append(dict(scenario=s['name'], intensity=intensity, period=period + 1, run=run, tries=tries,
                                 t_start=temperatures[0], t_end=temperatures[1], cost=cost, default_cost=default))
    return rows


def main():
    args = options(__doc__, models=True).parse_args()
    cases = [(change, n, times) for n in sorted(args.workstations, reverse=True) for change in args.changes for times in (1, RATIO_WITH_9) if times == 1 or n == 16]
    todo = [c for c in cases if not sa_layouts_path(args.out / 'results', *c).exists()]
    print(f'{len(cases)} cases, {len(cases) - len(todo)} already done')

    pairs = {}
    for (n, change, _), found in run_jobs(tune, [(n, change, t) for change, n, times in todo if times == 1 for t in T_STARTS], args.jobs):
        pairs.setdefault((change, n, 1), []).extend(found)
    chosen = {case: min(found)[1] for case, found in pairs.items()}
    for change, n, times in todo:
        if times > 1:
            with open(args.models / 'simulated_annealing' / f'{case_name(change, n)}.json') as f:
                stored = json.load(f)['current']
            chosen[change, n, times] = stored['t_start'], stored['t_end']
        print(f"{case_name(change, n)}, {times} x the layouts of PPO: {chosen[change, n, times][0]:g} -> {chosen[change, n, times][1]:g}")

    rows = {}
    jobs = [(n, change, times, run, intensity, chosen[change, n, times]) for change, n, times in todo for run in (SEEDS if times == 1 else SEEDS[:1]) for intensity in INTENSITIES]
    for (n, change, times, *_), lines in run_jobs(test, sorted(jobs, key=lambda j: -j[2]), args.jobs, lambda c: ' '.join(map(str, c[:5]))):
        rows.setdefault((change, n, times), []).extend(lines)
    for case, lines in rows.items():
        write_csv(sa_layouts_path(args.out / 'results', *case), sorted(lines, key=lambda r: (r['run'], r['scenario'], r['period'])))


if __name__ == '__main__':
    main()
