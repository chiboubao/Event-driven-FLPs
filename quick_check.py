"""
Does everything work on this computer? Runs a short version of every script, and compares its results with those of the paper.

  python quick_check.py                 about 4 minutes on the computer of the paper
  python quick_check.py --at-a-time 1   one check at a time, for a small computer

  ok          the script works, and its results are those of the paper wherever they can be compared
  DIFFERENT   the script works, but some results are not exactly those of the paper. Another processor or other versions of the
              packages can be the reason
  FAILED      the script stopped with an error: read its log
  skipped     Gurobi is not installed, or has no licence

The new files and the logs are in runs/quick_check/, which is emptied first. Nothing else is modified.
"""
import argparse
import filecmp
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import PackageNotFoundError, version

from flp.methods.milp.solvers import solve_milp
from flp.problem.environment import FLPEnv
from flp.problem.scenarios import period_demands
from flp.results import read_csv, solutions
from flp.settings import CHANGES, DATA, RESULTS, ROOT, RUNS

OUT = RUNS / 'quick_check'
PAPER = OUT / 'analysis' / 'results'         # copy of the raw results of the paper, from which the tables and figures are made again


# ----------------------------------------------------------------------------------- comparisons with the paper
# Each function returns (number of results that are those of the paper, number of results compared, what they are).
def same_lines(name, folder, keys, fields, what, only=lambda line: True):
    """The new csv files of results/raw/<folder> against the stored ones."""
    same = total = 0
    for path in (OUT / name / 'results' / 'raw' / folder).glob('*.csv'):
        of = lambda line: tuple(line[k] for k in keys)
        stored = {of(line): line for line in read_csv(RESULTS / 'raw' / folder / path.name)}
        for line in filter(only, read_csv(path)):
            total += 1
            same += all(line[f] == stored[of(line)][f] for f in fields)
    return same, total, what


def same_optima(name, solver):
    same = total = 0
    for change in CHANGES:
        stored = solutions(RESULTS, solver, change, 4)
        for period, entry in solutions(OUT / name / 'results', solver, change, 4).items():
            total += 1
            same += entry['status'] == 'optimal' and abs(entry['cost'] - stored[period]['cost']) < 1e-6
    return same, total, 'optima'


def same_enumeration(name):
    stored = {(r['change'], r['demand']): r['cost'] for r in read_csv(RESULTS / 'raw' / 'enumeration_M4.csv')}
    lines = read_csv(OUT / name / 'results' / 'raw' / 'enumeration_M4.csv')
    return sum(stored[r['change'], r['demand']] == r['cost'] for r in lines), len(lines), 'optima'


def same_files(new, stored, names, what):
    different = [n for n in names if not (new / n).exists() or not filecmp.cmp(new / n, stored / n, shallow=False)]
    if different:
        what += ' (different: ' + ', '.join(different) + ')'
    return len(names) - len(different), len(names), what


def names_in(folder, *kinds):
    return sorted(p.name for p in folder.iterdir() if p.suffix in kinds)


# ---------------------------------------------------------------------------------------------------- the checks
def script(name, module, options=''):
    return ['-m', f'experiments.{module}', *options.split(), '--jobs', '2', '--out', OUT / name]


def figure(module):
    return ['-m', f'experiments.figures.{module}', '--results', PAPER]


def checks():
    """{name: (commands, comparison or None)}, the longest ones first."""
    case, redesign = '--workstations 4 --seeds 0 --scenarios 1', ('scenario', 'period')
    results = RESULTS / 'tables', RESULTS / 'figures'
    made_by_all = [n for n in names_in(results[1], '.png', '.pdf', '.csv') if n.startswith('score_against')]
    others = [n for n in names_in(results[1], '.png', '.pdf') if n not in made_by_all]
    return {
        'tables': ([['-m', 'experiments.analyse.all', '--results', PAPER]], lambda: same_files(PAPER / 'tables', results[0], names_in(results[0], '.txt', '.csv'), 'tables')),
        'tune_sa': ([script('tune_sa', 'train.tune_sa', '--workstations 4 --changes FM --scenarios 1 --runs 1')], None),
        'example': ([['example.py']], None),
        'figures': ([figure(m) for m in ('redesign', 'decision', 'training', 'configurations')], lambda: same_files(PAPER / 'figures', results[1], others, 'figures')),
        'test_ppo_and_sa': ([script('test_ppo_and_sa', 'test.test_ppo_and_sa', '--workstations 4 9 --changes VM --seeds 0 --scenarios 1')],
                            lambda: same_lines('test_ppo_and_sa', 'ppo_and_sa', ('scenario', 'period', 'method', 'start', 'episodes'), ('cost', 'layout'),
                                               'redesigns of PPO', lambda line: line['method'] == 'ppo')),
        'calibrate_ppo': ([script('calibrate_ppo', 'train.calibrate_ppo', '--steps 8192 --seeds 0 --scenarios 1')], None),
        'train_ppo': ([script('train_ppo', 'train.train_ppo', '--workstations 4 --changes VM --seeds 0 --steps 16384')], None),
        'test_search': ([script('test_search', 'test.test_search', '--workstations 4 --seeds 0')],
                        lambda: same_lines('test_search', 'search', (*redesign, 'episodes'), ('ppo_different', 'sa_different'), 'redesigns')),
        'test_sa_layouts': ([script('test_sa_layouts', 'test.test_sa_layouts', '--workstations 4 --changes FM')],
                            lambda: same_lines('test_sa_layouts', 'sa_layouts', (*redesign, 'run'), ('cost', 't_start', 't_end'), 'redesigns of simulated annealing')),
        'test_milp_highs': ([script('test_milp_highs', 'test.test_milp', '--solver highs --workstations 4 --scenarios 1')], lambda: same_optima('test_milp_highs', 'highs')),
        'test_milp_gurobi': ([script('test_milp_gurobi', 'test.test_milp', '--solver gurobi --workstations 4 --scenarios 1')], lambda: same_optima('test_milp_gurobi', 'gurobi')),
        'validate_ppo': ([script('validate_ppo', 'train.validate_ppo', case)],
                         lambda: same_lines('validate_ppo', 'ppo_validation', (*redesign, 'trained_on', 'episodes', 'rule'), ('cost', 'moves_back'), 'redesigns of PPO')),
        'test_ppo_policies': ([script('test_ppo_policies', 'test.test_ppo_policies', case)],
                              lambda: same_lines('test_ppo_policies', 'ppo_policies', redesign, ('cost',), 'redesigns of PPO')),
        'without_the_rule': ([script('without_the_rule', 'test.test_ppo_policies', case + ' --without-rule')],
                             lambda: same_lines('without_the_rule', 'ppo_policies_without_rule', redesign, ('cost',), 'redesigns of PPO')),
        'test_enumeration': ([script('test_enumeration', 'test.test_enumeration', '--scenarios 1')], lambda: same_enumeration('test_enumeration')),
        'make_scenarios': ([['-m', 'experiments.make_scenarios']], lambda: same_files(RUNS / 'data', DATA, [n for n in names_in(DATA, '.json') if 'reference' not in n], 'files of scenarios')),
        'episode': ([['episode.py', '--moves', '5', '--out', OUT / 'episode.gif']], None)}


def run(name, commands, comparison):
    """(status, seconds, remark) of a check. Its output goes to runs/quick_check/<name>.log."""
    begin, log = time.time(), OUT / f'{name}.log'
    with open(log, 'w', encoding='utf-8') as f:
        for command in commands:
            if subprocess.run([sys.executable, *map(str, command)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode:
                return 'FAILED', time.time() - begin, f'read {log}'
    if comparison is None:
        return 'ok', time.time() - begin, ''
    same, total, what = comparison()
    return ('ok' if same == total > 0 else 'DIFFERENT'), time.time() - begin, f'{same} of {total} {what} as in the paper'


def gurobi_works():
    try:
        solve_milp(FLPEnv(4, lookahead=False), next(iter(period_demands(4).values())), 'gurobi')
        return True
    except Exception:                                      # not installed, no licence, or no internet for a web licence
        return False


def show_packages():
    print(f'Python {sys.version.split()[0]} (3.11 in the paper)')
    for line in (ROOT / 'requirements.txt').read_text(encoding='utf-8').splitlines():
        if '==' in line and not line.startswith('#'):
            name, wanted = line.split('==')
            try:
                found = version(name)
            except PackageNotFoundError:
                found = 'missing'
            print(f'  {name:<12}{found:<14}{"" if found.split("+")[0] == wanted else f"another version than in the paper: {wanted}"}'.rstrip())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--at-a-time', type=int, default=max(1, min(4, (os.cpu_count() or 1) // 4)), help='checks that run side by side (default here: %(default)s)')
    args = parser.parse_args()
    begin = time.time()
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(RESULTS / 'raw', PAPER / 'raw')
    show_packages()
    print()

    found = {}

    def report(name, status, seconds, remark):
        found[name] = status
        print(f'{status:<10} {name:<18} {seconds:>4.0f} s   {remark}'.rstrip(), flush=True)

    report('unit_tests', *run('unit_tests', [['-m', 'unit_tests']], None))         # alone, because one of them measures a time
    todo = checks()
    if not gurobi_works():
        del todo['test_milp_gurobi']
        report('test_milp_gurobi', 'skipped', 0, 'Gurobi is not installed, or has no licence')
    with ThreadPoolExecutor(args.at_a_time) as pool:
        running = {pool.submit(run, name, *check): name for name, check in todo.items()}
        for job in as_completed(running):
            report(running[job], *job.result())

    count = {status: sum(s == status for s in found.values()) for status in ('ok', 'DIFFERENT', 'FAILED', 'skipped')}
    print(f"\n{len(found)} checks in {(time.time() - begin) / 60:.1f} minutes: " + ', '.join(f'{n} {status}' for status, n in count.items() if n))
    sys.exit(1 if count['FAILED'] else 0)


if __name__ == '__main__':
    main()
