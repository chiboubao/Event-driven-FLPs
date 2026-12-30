"""
Every table of the paper, and the two figures of results, from the raw results (1 to 2 minutes).

  python -m experiments.analyse.all                                                    the results of the paper
  python -m experiments.analyse.all --results runs/results --models runs/models        new runs (they must be complete)
"""
from pathlib import Path

from experiments.analyse import (computing_times, earlier_demands, equal_time, moving_cost, optimum, policies, reaction_time,
                                 score_against_changes, score_against_time, search, sizes, solvers, temperatures, training_demands, validation)
from experiments.analyse.common import arguments
from flp.settings import MODELS

if __name__ == '__main__':
    parser = arguments(__doc__)
    parser.add_argument('--models', type=Path, default=MODELS)
    args = parser.parse_args()
    for analysis in (sizes, validation, training_demands, equal_time, reaction_time, score_against_time, solvers, optimum, policies, moving_cost,
                     score_against_changes, search):
        analysis.main(args.results)
        print('\n' + '=' * 120 + '\n')
    for analysis in (computing_times, temperatures, earlier_demands):
        analysis.main(args.results, args.models)
        print('\n' + '=' * 120 + '\n')
