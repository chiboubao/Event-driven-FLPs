"""
The central figure of the paper: score of every method against its computing time, at 9 and 16 workstations.

  python -m experiments.analyse.score_against_time       -> results/figures/score_against_time.png, .pdf and .csv

A line for each solver (its best layout found so far) and three marks for PPO and SA (K = 1, 16 and 64), enlarged in a
small frame. At 4 workstations both solvers finish in the first seconds: this size is in the csv file only.
"""
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from experiments.analyse.common import SOLVERS, Case, arguments
from flp.plotting import AXIS, COLOR, INK2, STYLE, plt, save_figure
from flp.results import write_csv
from flp.settings import CHANGES, EPISODES, SIZES, TIME_LIMIT

MARKS = {'ppo': ('PPO', 'o', 'PPO, best of 1, 16 and 64 episodes'), 'sa': ('SA', 's', 'SA, exactly the same time as PPO')}
TITLE = {'FM': 'quantity changes', 'VM': 'product mix changes'}


def points(case):
    """{method: [(seconds, score), ...]}"""
    out = {}
    for method, (name, _, _) in MARKS.items():
        out[name] = [(round(case.table(method, 'current', k, 'seconds').mean(), 4),
                      round(case.score(case.table(method, 'current', k, 'cost').mean(axis=1)), 3)) for k in EPISODES]
    for solver, name in SOLVERS.items():
        times = np.unique(np.round(np.geomspace(1, TIME_LIMIT, 120), 2))
        out[name] = [(float(t), round(case.score(case.solver_cost(solver, t)), 3)) for t in times]
    return out


def draw(ax, xy):
    """One panel. Returns {legend text: line}."""
    handles = {}
    for solver, width in (('gurobi', 1.8), ('highs', 1.3)):
        handles[f'MILP with {SOLVERS[solver]}, best layout found so far'], = ax.plot(
            *zip(*xy[SOLVERS[solver]]), color=COLOR[solver], linewidth=width, drawstyle='steps-post')
    ax.set_xscale('log')
    ax.set_xlim(0.01, 1000)
    ax.set_ylim(0, 110)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 1, 10, 60, 300, 900]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.xaxis.set_minor_formatter(NullFormatter())

    zoom = ax.inset_axes([0.10, 0.11, 0.28, 0.52])
    for method, (name, marker, label) in MARKS.items():
        style = dict(color=COLOR[method], marker=marker, markeredgecolor='white', zorder=4)
        handles[label], = ax.plot(*zip(*xy[name]), linewidth=1, markersize=4, markeredgewidth=0.5, **style)
        zoom.plot(*zip(*xy[name]), linewidth=1.4, markersize=7.5 if method == 'ppo' else 5, markeredgewidth=0.7, **style)      # both visible if equal
        zoom.annotate(name, xy[name][0], xytext=(0, 5 if method == 'sa' else -12), textcoords='offset points',
                      ha='center', fontsize=7.5, color=INK2)
    zoom.axhline(100, color=COLOR['gurobi'], linewidth=1, linestyle=(0, (4, 3)))
    times = [t for t, _ in xy['SA']]
    zoom.set_xscale('log')
    zoom.set_xlim(times[0] / 2, times[-1] * 2)
    zoom.set_ylim(86, 104)
    zoom.xaxis.set_major_locator(FixedLocator(times))
    zoom.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.1g}' if v < 1 else f'{v:.1f}'))
    zoom.xaxis.set_minor_locator(FixedLocator([]))
    zoom.yaxis.set_major_locator(FixedLocator([90, 95, 100]))
    zoom.tick_params(labelsize=7, length=2, pad=2)
    for side in zoom.spines.values():
        side.set(visible=True, color=AXIS, linewidth=0.8)
    return handles


def main(results):
    curves = {(n, change): points(Case(results, change, n)) for n in SIZES for change in CHANGES}
    path = results / 'figures' / 'score_against_time'
    sizes = [n for n in SIZES if n > 4]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(sizes), 2, figsize=(6.85, 5.9), sharex=True, sharey=True, squeeze=False, layout='constrained')
        for row, n in zip(axes, sizes):
            for ax, change in zip(row, CHANGES):
                handles = draw(ax, curves[n, change])
                ax.set_title(f'{n} workstations, {TITLE[change]}', fontsize=9)
                ax.tick_params(labelsize=8)
            row[0].set_ylabel('score', fontsize=8.5)
        for ax in axes[-1]:
            ax.set_xlabel('computing time (s, log scale)', fontsize=8.5)
        for name, at, shift in (('Gurobi', (3.3, 88), (8, -14)), ('HiGHS', (10, 57), (8, -10))):
            axes[0][0].annotate(name, at, xytext=shift, textcoords='offset points', fontsize=8, color=INK2)
        fig.legend(handles.values(), handles.keys(), loc='outside lower center', ncol=2, fontsize=8.5)
        save_figure(fig, path)
    write_csv(path.with_suffix('.csv'), [dict(workstations=n, change=change, method=name, seconds=t, score=score)
                                         for (n, change), xy in curves.items() for name, values in xy.items() for t, score in values])
    print(f'figure: {path}.png, .pdf and .csv')


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
