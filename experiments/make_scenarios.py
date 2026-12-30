"""
Make the demand scenarios of data/ again, from their random seeds.

  python -m experiments.make_scenarios                 test and validation scenarios, in runs/data/ (a few seconds)
  python -m experiments.make_scenarios --reference     also the reference costs of the validation scenarios (about 2 minutes)

The files are identical to those of data/ (checked by unit_tests/test_problem.py). The reference costs are used only to
choose the clipping ratio of PPO: the best of 2 runs of simulated annealing with 100,000 iterations.
"""
import argparse
import json

from flp.methods.simulated_annealing import simulated_annealing
from flp.problem.environment import FLPEnv
from flp.problem.scenarios import load_set, make_set
from flp.runner import run_jobs
from flp.settings import CALIBRATION, CHANGES, JOBS, RUNS, SIZES, case_name


def reference_case(n, name, demand):
    env = FLPEnv(n, lookahead=False)
    env.set_demand(demand)
    default = env.cost_of(env.default_layout)
    return name, default, min(simulated_annealing(env, demand, 0.05, 0.002, iterations=100_000, seed=s)[0] for s in (0, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--reference', action='store_true')
    parser.add_argument('--jobs', type=int, default=JOBS)
    args = parser.parse_args()
    out = RUNS / 'data'
    out.mkdir(parents=True, exist_ok=True)
    for subset in ('test', 'validation'):
        for n in SIZES:
            for change in CHANGES:
                path = out / f'{subset}_{case_name(change, n)}.json'
                path.write_text(json.dumps(make_set(n, change, subset)))
                print(path)
    if args.reference:
        n, change = CALIBRATION['workstations'], CALIBRATION['change']
        cases = [(n, f"{s['name']}|{p}", d) for _, s in load_set(n, change, 'validation') for p, d in enumerate(s['demands'])]
        found = {r[0]: r[1:] for _, r in run_jobs(reference_case, cases, args.jobs, lambda c: c[1])}
        path = out / f'validation_reference_{case_name(change, n)}.json'
        reference = {name: dict(default=found[name][0], reference=found[name][1]) for _, name, _ in cases}
        path.write_text(json.dumps(reference, indent=0))
        print(path)


if __name__ == '__main__':
    main()
