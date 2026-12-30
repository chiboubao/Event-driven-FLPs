"""
The files of results/raw/ (and of runs/results/raw/ for new runs): paths, reading and writing.

  ppo_and_sa/<FM|VM>_M<N>_seed<s>.csv                  one line per period, method, start and number of episodes
  ppo_policies/policy_<FM|VM>_on_<FM|VM>_M<N>_seed<s>.csv   one line per period; ppo_policies_without_rule/ has the same files
  ppo_validation/<FM|VM>_M<N>_seed<s>.csv              PPO on the validation scenarios, with and without the rule of no return
  search/<FM|VM>_M<N>_seed<s>.csv                      layouts tried by PPO and simulated annealing, on a sample of the changes
  sa_layouts/<FM|VM>_M<N>_x<times>.csv                 simulated annealing with a number of layouts instead of a time
  milp_<highs|gurobi>/solutions_<FM|VM>_M<N>.json      one entry per period
  milp_<highs|gurobi>/progress_M<N>.csv                best cost over time, one line per improvement
  enumeration_M4.csv                                   optimum of each demand with 4 workstations, every layout being listed
"""
import csv
import json

from flp.problem.scenarios import same_demands
from flp.settings import SEEDS, case_name


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    """rows: list of dictionaries with the same keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def write_entries(path, entries):
    """A json dictionary with one entry per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('{\n' + ',\n'.join(f'{json.dumps(k)}: {json.dumps(v)}' for k, v in entries.items()) + '\n}\n')


def period_name(row):
    """'<scenario>|<period>' of a csv line. The files count the periods from 1, the names from 0."""
    return f"{row['scenario']}|{int(row['period']) - 1}"


# ------------------------------------------------------------------------------------- PPO and annealing
def ppo_and_sa_path(results, change, n, seed):
    return results / 'raw' / 'ppo_and_sa' / f'{case_name(change, n, seed)}.csv'


def ppo_policies_path(results, policy, change, n, seed, rule=True):
    """policy: the kind of change of the training. rule: an episode never goes back to a layout already visited."""
    return results / 'raw' / ('ppo_policies' if rule else 'ppo_policies_without_rule') / f'policy_{policy}_on_{case_name(change, n, seed)}.csv'


def ppo_validation_path(results, change, n, seed):
    return results / 'raw' / 'ppo_validation' / f'{case_name(change, n, seed)}.csv'


def search_path(results, change, n, seed):
    return results / 'raw' / 'search' / f'{case_name(change, n, seed)}.csv'


def sa_layouts_path(results, change, n, times):
    """times: layouts tried for each layout that PPO visits in 16 episodes."""
    return results / 'raw' / 'sa_layouts' / f'{case_name(change, n)}_x{times}.csv'


def ppo_and_sa(results, change, n):
    """
    The demand changes (periods 2 to 5) of the test at equal time:
      runs      {(method, start, K): {period name: [line of each trained model]}}, numbers converted
      default   {period name: cost of the default layout}
    """
    runs, default = {}, {}
    for seed in SEEDS:
        for r in read_csv(ppo_and_sa_path(results, change, n, seed)):
            if int(r['period']) > 1:
                name = period_name(r)
                default[name] = float(r['default_cost'])
                runs.setdefault((r['method'], r['start'], int(r['episodes'])), {}).setdefault(name, []).append(
                    dict(cost=float(r['cost']), seconds=float(r['seconds']), changed=int(r['workstations_changed']),
                         iterations=int(r['iterations'] or 0)))                  # iterations: simulated annealing only
    assert all(set(v) == set(default) and {len(x) for x in v.values()} == {len(SEEDS)} for v in runs.values())
    return runs, default


# ------------------------------------------------------------------------------------------------- MILP
def solutions_path(results, solver, change, n):
    return results / 'raw' / f'milp_{solver}' / f'solutions_{case_name(change, n)}.json'


def enumeration_path(results):
    return results / 'raw' / 'enumeration_M4.csv'


def progress_path(results, solver, n):
    return results / 'raw' / f'milp_{solver}' / f'progress_M{n}.csv'


def solutions(results, solver, change, n):
    """{period name: dict(cost, bound, status, seconds, layout, ...)}"""
    with open(solutions_path(results, solver, change, n), encoding='utf-8') as f:
        return json.load(f)


def progress(results, solver, n):
    """{(change, period name): [(second, cost), ...]} for every test period; the last one is the final result."""
    steps = {}
    for r in read_csv(progress_path(results, solver, n)):
        steps.setdefault((r['change'], r['demand']), []).append((float(r['second']), float(r['cost'])))
    return {name: steps[first] for first, names in same_demands(n).items() for name in names}
