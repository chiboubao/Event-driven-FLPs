"""
Computing times: training of PPO, time per demand change of every method, and number of redesigns that repay a training.

  python -m experiments.analyse.computing_times       -> results/tables/computing_times.txt

The trainings are read in the training logs of models/ppo/ (--models for another folder).
"""
from pathlib import Path

import numpy as np

from experiments.analyse.common import SOLVERS, Case, arguments, save_table, text_table
from flp.results import read_csv
from flp.settings import CHANGES, EPISODES, MODELS, POLICY, SEEDS, SIZES, TIME_LIMIT, case_name


def training_minutes(models, n):
    logs = [read_csv(models / 'ppo' / case_name(POLICY, n, seed) / 'training_log.csv') for seed in SEEDS]
    return [float(log[-1]['seconds']) / 60 for log in logs]


def redesign_seconds(case):
    """{method: seconds of every redesign}"""
    times = {f'PPO, K = {k}': case.table('ppo', 'current', k, 'seconds') for k in EPISODES}
    for solver, name in SOLVERS.items():
        times[f'MILP with {name}'] = np.array([e['seconds'] for e in case.solution[solver]])
    return times


def repaid(case, minutes, solver, k):
    """
    (mean time that the solver needs to equal PPO, number of redesigns that repay one training). The time saved by a
    redesign is this time minus the time of PPO. A solver that never equals PPO counts for its 15 minutes.
    """
    equal = np.minimum(case.seconds_to_equal(solver, case.table('ppo', 'current', k, 'cost')), TIME_LIMIT).mean()
    saved = equal - case.table('ppo', 'current', k, 'seconds').mean()
    return equal, 60 * np.mean(minutes) / saved if saved > 0 else np.inf


def main(results, models=MODELS):
    training, redesign, payback = [], [], []
    for n in SIZES:
        minutes = training_minutes(models, n)
        training.append([n, *(f'{v:.1f}' for v in (np.mean(minutes), min(minutes), max(minutes)))])
        for change in CHANGES:
            case, name = Case(results, change, n), f'{n} {change}'
            for method, t in redesign_seconds(case).items():
                values = t.mean(), np.median(t), np.percentile(t, 95), t.max()
                redesign.append([name, method, *(f'{v:.3f}' for v in values)])
            for k in (16, 64):
                row = [name, k, f'{np.mean(minutes):.1f} min']
                for solver in SOLVERS:
                    equal, redesigns = repaid(case, minutes, solver, k)
                    row += [f'{equal:.1f} s', 'never' if np.isinf(redesigns) else f'{redesigns:,.0f}']
                payback.append(row)
    save_table(results, 'computing_times', [
        'COMPUTING TIMES   (made by experiments/analyse/computing_times.py)', '',
        'Intel Core Ultra 7 255HX, 32 GB; fast cores only, 4 jobs at a time; 2 threads per training, 1 thread for the rest', '', '',
        f'TRAINING OF PPO: minutes per trained model, 5 models per workshop size, trained on {POLICY} changes', '',
        *text_table(['workstations', 'mean', 'min', 'max'], training), '', '',
        'ONE REDESIGN: seconds per demand change, from the layout in place. SA has the time of PPO', '',
        *text_table(['case', 'method', 'mean', 'median', '95% below', 'max'], redesign, left=2), '', '',
        'WHEN IS ONE TRAINING REPAID? Against a solver, by the time saved at each redesign', '',
        'to equal: mean time that the solver needs to find a layout as cheap as that of PPO (15 minutes if it never does)',
        'repaid after: number of redesigns after which this time, minus that of PPO, is more than the time of one training',
        'Against SA, a training is never repaid: with the same time, PPO is never significantly better (equal_time.txt)', '',
        *text_table(['case', 'K', 'training', *(f'{name} {x}' for name in SOLVERS.values() for x in ('to equal', 'repaid after'))], payback)])


if __name__ == '__main__':
    parser = arguments(__doc__)
    parser.add_argument('--models', type=Path, default=MODELS)
    args = parser.parse_args()
    main(args.results, args.models)
