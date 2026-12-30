"""
How much do the temperatures of simulated annealing matter, and how long did their choice take?

  python -m experiments.analyse.temperatures       -> results/tables/temperatures.txt and temperatures.csv

The 23 pairs tried by experiments/train/tune_sa.py on the 18 tuning scenarios, from the layout in place. The results are read in
models/simulated_annealing/ (--models for another folder).
"""
import json
from pathlib import Path

import numpy as np

from experiments.analyse.common import arguments, save_table, text_table
from flp.results import write_csv
from flp.settings import CHANGES, INTENSITIES, MODELS, PERIODS, SIZES, TUNING, case_name


def main(results, models=MODELS):
    rows = []
    runs = TUNING['runs'] * len(INTENSITIES) * TUNING['scenarios_per_intensity'] * PERIODS
    for n in SIZES:
        for change in CHANGES:
            with open(models / 'simulated_annealing' / f'{case_name(change, n)}.json') as f:
                tuning = json.load(f)
            grid = sorted((g for g in tuning['grid'] if g['start'] == 'current'), key=lambda g: g['mean_cost_ratio'])
            assert (grid[0]['t_start'], grid[0]['t_end']) == (tuning['current']['t_start'], tuning['current']['t_end'])
            cost, pair = [100 * g['mean_cost_ratio'] for g in grid], [f"{g['t_start']:g} -> {g['t_end']:g}" for g in grid]
            rows.append(dict(workstations=n, change=change, pairs=len(grid), best_pair=pair[0], best=cost[0], median=float(np.median(cost)),
                             worst=cost[-1], worst_pair=pair[-1], minutes=len(grid) * runs * tuning['mean_seconds_per_run'] / 60))
    write_csv(results / 'tables' / 'temperatures.csv', [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
    save_table(results, 'temperatures', [
        'TEMPERATURES OF SIMULATED ANNEALING   (made by experiments/analyse/temperatures.py)', '',
        f'cost: mean cost in % of that of the default layout, over {runs} runs on the tuning scenarios, from the layout in place',
        'minutes: computing time of simulated annealing for all the pairs, one run at a time', '',
        *text_table(['case', 'pairs', 'best pair', 'its cost', 'median cost', 'worst cost', 'worst pair', 'minutes'],
                    [[f"{r['workstations']} {r['change']}", r['pairs'], r['best_pair'], *(f'{r[k]:.1f}%' for k in ('best', 'median', 'worst')), r['worst_pair'],
                      f"{r['minutes']:.0f}"] for r in rows])])


if __name__ == '__main__':
    parser = arguments(__doc__)
    parser.add_argument('--models', type=Path, default=MODELS)
    args = parser.parse_args()
    main(args.results, args.models)
