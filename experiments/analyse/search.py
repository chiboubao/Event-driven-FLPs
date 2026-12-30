"""
How do PPO and simulated annealing (SA) search? The number of layouts that each one tries in the same time, the time of one try, and,
on a sample of the demand changes, how many of these layouts are different and where PPO spends its time. Then the results of SA with
a number of layouts instead of a time.

  python -m experiments.analyse.search       -> results/tables/search.txt, search.csv and sa_layouts.csv

Both methods start from the layout in place. The sample is made by experiments/test/test_search.py, and the last results by
experiments/test/test_sa_layouts.py.
"""
import numpy as np

from experiments.analyse.common import Case, arguments, holm, paired_test, save_table, text_table
from experiments.test.test_sa_layouts import RATIO_WITH_9
from flp.results import period_name, read_csv, sa_layouts_path, search_path, write_csv
from flp.settings import CHANGES, EPISODES, SEEDS, SIZES, episode_length


def sample(results, change, n, k):
    """Means over the redesigns of the sample, or nothing if this case is not in it."""
    lines = [r for seed in SEEDS for r in read_csv(search_path(results, change, n, seed)) if int(r['episodes']) == k]
    if not lines:
        return {}
    total = {key: sum(float(r[key]) for r in lines) for key in ('ppo_seconds', 'network_seconds', 'savings_seconds', 'ppo_moves', 'ppo_different', 'sa_tries', 'sa_different')}
    return dict(sample=len(lines), different_ppo=total['ppo_different'] / len(lines), different_percent_ppo=100 * total['ppo_different'] / total['ppo_moves'],
                different_sa=total['sa_different'] / len(lines), different_percent_sa=100 * total['sa_different'] / total['sa_tries'],
                network_percent=100 * total['network_seconds'] / total['ppo_seconds'], savings_percent=100 * total['savings_seconds'] / total['ppo_seconds'])


def with_layouts(results, case, change, n, times):
    """SA with `times` as many layouts as 16 episodes of PPO, against these 16 episodes."""
    lines = {}
    for r in read_csv(sa_layouts_path(results, change, n, times)):
        if int(r['period']) > 1:
            lines.setdefault(period_name(r), []).append(r)
    assert sorted(lines) == case.names
    first = lines[case.names[0]]
    sa = case.scores(np.array([np.mean([float(r['cost']) for r in lines[k]]) for k in case.names]))
    ppo = case.scores(case.table('ppo', 'current', 16, 'cost').mean(axis=1))
    return dict(workstations=n, change=change, times=times, tries=int(first[0]['tries']), runs=len(first), t_start=float(first[0]['t_start']),
                t_end=float(first[0]['t_end']), score_sa=sa.mean(), score_ppo=ppo.mean(), **paired_test(case.names, sa - ppo))


def main(results):
    rows, layouts = [], []
    for n in SIZES:
        for change in CHANGES:
            case = Case(results, change, n)
            for k in EPISODES:
                mean = lambda method, field: float(case.table(method, 'current', k, field).mean())
                score = lambda method: case.score(case.table(method, 'current', k, 'cost').mean(axis=1))
                moves, tries = k * episode_length(n), mean('sa', 'iterations')
                rows.append(dict(workstations=n, change=change, episodes=k, seconds=mean('ppo', 'seconds'), moves_ppo=moves, tries_sa=tries, ratio=tries / moves,
                                 microseconds_ppo=1e6 * mean('ppo', 'seconds') / moves, microseconds_sa=1e6 * mean('sa', 'seconds') / tries,
                                 score_ppo=score('ppo'), score_sa=score('sa'), **sample(results, change, n, k)))
            layouts += [with_layouts(results, case, change, n, times) for times in ((1, RATIO_WITH_9) if n == 16 else (1,))]
    for r, p in zip(layouts, holm([r['p'] for r in layouts])):
        r['holm'] = p
    fields = list(max(rows, key=len))
    number = lambda v: round(float(v), 5) if isinstance(v, float) else v
    write_csv(results / 'tables' / 'search.csv', [{f: number(r.get(f, '')) for f in fields} for r in rows])
    write_csv(results / 'tables' / 'sa_layouts.csv', [{k: number(v) for k, v in r.items()} for r in layouts])
    name = lambda r: f"{r['workstations']} {r['change']}"
    save_table(results, 'search', [
        'HOW DO PPO AND SA SEARCH?   (made by experiments/analyse/search.py)', '', '',
        'LAYOUTS TRIED IN THE SAME TIME: means over 300 demand changes x 5 runs', '',
        'moves of PPO: layouts met by its K episodes; tries of SA: layouts whose cost it calculates; ratio: tries of SA / moves of PPO',
        'us: microseconds for one move of PPO, or one try of SA', '',
        *text_table(['case', 'K', 'time', 'moves of PPO', 'tries of SA', 'ratio', 'us PPO', 'us SA', 'score PPO', 'score SA'],
                    [[name(r), r['episodes'], f"{r['seconds']:.2f} s", f"{r['moves_ppo']:,}", f"{r['tries_sa']:,.0f}", f"{r['ratio']:.1f}", f"{r['microseconds_ppo']:.0f}",
                      f"{r['microseconds_sa']:.1f}", f"{r['score_ppo']:.1f}", f"{r['score_sa']:.1f}"] for r in rows]), '', '',
        'DIFFERENT LAYOUTS, up to symmetry, and time of PPO: means over a sample of the demand changes (experiments/test/test_search.py)', '',
        'network, savings: part of the time of PPO that is spent in its network, and in the estimated savings of the possible moves', '',
        *text_table(['case', 'K', 'redesigns', 'different, PPO', 'of its moves', 'different, SA', 'of its tries', 'network', 'savings'],
                    [[name(r), r['episodes'], r['sample'], f"{r['different_ppo']:,.0f}", f"{r['different_percent_ppo']:.0f}%", f"{r['different_sa']:,.0f}",
                      f"{r['different_percent_sa']:.0f}%", f"{r['network_percent']:.0f}%", f"{r['savings_percent']:.0f}%"] for r in rows if 'sample' in r]), '', '',
        'SA WITH A NUMBER OF LAYOUTS INSTEAD OF A TIME, against 16 episodes of PPO (experiments/test/test_sa_layouts.py)', '',
        'x 1: as many layouts as the moves of PPO, with temperatures chosen for this number (5 runs)',
        f'x {RATIO_WITH_9}: the ratio measured with 9 workstations, with the temperatures of the test (1 run)',
        'SA - PPO: mean over the 75 scenarios, 95% interval, and Wilcoxon signed-rank test corrected for the number of comparisons (Holm)', '',
        *text_table(['case', 'times', 'layouts of SA', 'temperatures', 'score SA', 'score PPO', 'SA - PPO', '95% interval', 'p'],
                    [[name(r), f"x {r['times']}", f"{r['tries']:,}", f"{r['t_start']:g} -> {r['t_end']:g}", f"{r['score_sa']:.1f}", f"{r['score_ppo']:.1f}", f"{r['mean']:+.1f}",
                      f"[{r['low']:+.1f}, {r['high']:+.1f}]", '<0.001' if r['holm'] < 0.001 else f"{r['holm']:.3f}"] for r in layouts])])


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
