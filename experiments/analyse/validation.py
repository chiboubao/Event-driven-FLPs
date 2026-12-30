"""
The two choices on the use of PPO that were made on the validation scenarios (experiments/train/validate_ppo.py):
  1. does the rule of no return help? 16 episodes with the rule against 18 without it, about the same time;
  2. can one policy serve for both kinds of change?

  python -m experiments.analyse.validation       -> results/tables/validation.txt and validation.csv

Demand changes only (periods 2 to 5), mean of the 5 trained models. The unit of the intervals is the scenario: 24 for each kind of
change, 48 for both.
"""
import numpy as np

from experiments.analyse.common import arguments, paired_test, save_table, text_table
from flp.results import period_name, ppo_validation_path, read_csv, write_csv
from flp.settings import CHANGES, SEEDS, SIZES

# name in the table -> (trained on, episodes, rule of no return)
RUNS = {'VM, 16 episodes, with the rule': ('VM', '16', '1'), 'VM, 18 episodes, without it': ('VM', '18', '0'),
        'FM, 16 episodes, with the rule': ('FM', '16', '1')}


def lines_of(results, n, change):
    return [r for seed in SEEDS for r in read_csv(ppo_validation_path(results, change, n, seed)) if r['period'] != '1']


def cost_shares(lines, run):
    """{demand change: mean cost of the trained models, in % of that of the default layout}"""
    shares = {}
    for r in lines:
        if (r['trained_on'], r['episodes'], r['rule']) == run:
            shares.setdefault(period_name(r), []).append(100 * float(r['cost']) / float(r['default_cost']))
    return {name: np.mean(values) for name, values in shares.items()}


def main(results):
    rows, back = [], []
    for n in SIZES:
        cases = {change: lines_of(results, n, change) for change in CHANGES}
        for name, lines in (*cases.items(), ('both', sum(cases.values(), []))):
            with_rule, without, other = [cost_shares(lines, run) for run in RUNS.values()]
            names = list(with_rule)
            difference = lambda a, b: paired_test(names, np.array([a[k] - b[k] for k in names]))
            scenarios = lambda shares: np.mean([np.mean([v for k, v in shares.items() if k.split('|')[0] == s])
                                                for s in dict.fromkeys(k.split('|')[0] for k in shares)])
            rule, single = difference(with_rule, without), difference(with_rule, other)
            rows.append(dict(workstations=n, change=name, without_rule=scenarios(without), with_rule=scenarios(with_rule), rule_difference=rule['mean'],
                             rule_low=rule['low'], rule_high=rule['high'], trained_on_fm=scenarios(other), trained_on_vm=scenarios(with_rule),
                             training_difference=single['mean'], training_low=single['low'], training_high=single['high']))
            if name in cases:
                single_episode = [r for r in lines if r['episodes'] == '1']
                moves, returns = [sum(int(r[k]) for r in single_episode) for k in ('moves', 'moves_back')]
                back.append((f'{n} {name}', moves, returns, 100 * returns / moves))
                rows[-1]['moves_back_percent'] = back[-1][3]
    fields = [*dict.fromkeys(k for r in rows for k in r)]
    write_csv(results / 'tables' / 'validation.csv', [{k: round(float(r[k]), 5) if isinstance(r.get(k), float) else r.get(k, '') for k in fields} for r in rows])
    case = lambda r: f"{r['workstations']} {r['change']}"
    interval = lambda r, k: f"[{r[f'{k}_low']:+.2f}, {r[f'{k}_high']:+.2f}]"
    save_table(results, 'validation', [
        'TWO CHOICES ON THE USE OF PPO, ON THE VALIDATION SCENARIOS   (made by experiments/analyse/validation.py)', '',
        'cost: mean cost of the layouts, in % of that of the default layout; a negative difference is a gain',
        '95% interval of the difference: 24 scenarios for one kind of change, 48 for both', '', '',
        'THE RULE OF NO RETURN, policy trained on VM: 16 episodes with the rule, 18 without it', '',
        *text_table(['case', 'without', 'with the rule', 'difference', '95% interval'],
                    [[case(r), f"{r['without_rule']:.2f}", f"{r['with_rule']:.2f}", f"{r['rule_difference']:+.2f}", interval(r, 'rule')] for r in rows]), '', '',
        'ONE POLICY FOR BOTH KINDS OF CHANGE: trained on VM - trained on FM, 16 episodes with the rule', '',
        *text_table(['case', 'trained on FM', 'trained on VM', 'difference', '95% interval'],
                    [[case(r), f"{r['trained_on_fm']:.2f}", f"{r['trained_on_vm']:.2f}", f"{r['training_difference']:+.2f}", interval(r, 'training')] for r in rows]), '', '',
        'MOVES THAT GO BACK TO A LAYOUT ALREADY VISITED: a single episode without the rule, policy trained on VM', '',
        *text_table(['case', 'moves', 'moves back', 'share'], [[name, f'{moves:,}', f'{returns:,}', f'{share:.1f}%'] for name, moves, returns, share in back])])


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
