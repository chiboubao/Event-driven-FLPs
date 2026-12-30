"""
Two questions on the PPO policies, with the best of 16 episodes from the layout in place:
  1. does a policy trained on one kind of change also work on the other kind?
  2. what does the rule bring, that an episode never goes back to a layout already visited?

  python -m experiments.analyse.policies       -> results/tables/policies.txt and policies.csv

Mean cost of the 5 trained models, same score as in the other tables.
"""
import numpy as np

from experiments.analyse.common import SCORE, arguments, holm, paired_test, save_table, text_table
from flp.results import period_name, ppo_policies_path, read_csv, solutions, write_csv
from flp.settings import CHANGES, INTENSITIES, POLICY, SEEDS, SIZES


def measures(results, policy, change, n, rule):
    """Arrays with one value per demand change: name, intensity, score and workstations changed (means of the 5 models)."""
    lines, reference = {}, solutions(results, 'gurobi', change, n)
    for seed in SEEDS:
        for r in read_csv(ppo_policies_path(results, policy, change, n, seed, rule)):
            if int(r['period']) > 1:
                lines.setdefault(period_name(r), []).append(r)
    names = sorted(lines)
    mean = lambda field: np.array([np.mean([float(r[field]) for r in lines[k]]) for k in names])
    cost, default, best = mean('cost'), mean('default_cost'), np.array([reference[k]['cost'] for k in names])
    return dict(names=names, intensity=np.array([lines[k][0]['intensity'] for k in names]),
                score=100 * (default - cost) / (default - best), changed=mean('workstations_changed'))


def main(results):
    rows, other = [], next(c for c in CHANGES if c != POLICY)
    questions = {f'trained on {POLICY} - trained on {other}': ((POLICY, True), (other, True)),
                 f'with the rule - without it (trained on {POLICY})': ((POLICY, True), (POLICY, False))}
    differences = {question: [] for question in questions}
    for n in SIZES:
        for change in CHANGES:
            found = {(policy, rule): measures(results, policy, change, n, rule) for policy in CHANGES for rule in (True, False)}
            for (policy, rule), m in found.items():
                rows.append(dict(workstations=n, tested_on=change, trained_on=policy, rule=rule, score=m['score'].mean(),
                                 **{i: m['score'][m['intensity'] == i].mean() for i in INTENSITIES}, changed=m['changed'].mean()))
            for question, (a, b) in questions.items():
                differences[question].append((f'{n} {change}', paired_test(found[a]['names'], found[a]['score'] - found[b]['score'])))
    write_csv(results / 'tables' / 'policies.csv', [{k: round(float(v), 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
    save_table(results, 'policies', [
        'THE PPO POLICIES: KIND OF TRAINING, AND RULE OF NO RETURN   (made by experiments/analyse/policies.py)', '', SCORE,
        'low, medium, high: intensity of the change', 'changed: workstations whose site, corner or shape changed, per demand change',
        'rule: an episode never goes back to a layout already visited', '',
        *text_table(['workstations', 'tested on', 'trained on', 'rule', 'score', *INTENSITIES, 'changed'],
                    [[r['workstations'], r['tested_on'], r['trained_on'], 'yes' if r['rule'] else 'no',
                      *(f'{r[k]:.1f}' for k in ('score', *INTENSITIES, 'changed'))] for r in rows], left=4), '', '',
        'DIFFERENCES OF SCORE: mean over the 75 scenarios, 95% interval, and Wilcoxon signed-rank test corrected for the 6 cases (Holm)', '',
        *text_table(['difference', 'case', 'mean', '95% interval', 'p'],
                    [[question, case, f"{d['mean']:+.1f}", f"[{d['low']:+.1f}, {d['high']:+.1f}]", '<0.001' if p < 0.001 else f'{p:.3f}']
                     for question, lines in differences.items() for (case, d), p in zip(lines, holm([d['p'] for _, d in lines]))], left=2)])


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
