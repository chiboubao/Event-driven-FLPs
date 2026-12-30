"""
Figure: score of every method against the number of workstations that it changes at each redesign.

  python -m experiments.analyse.score_against_changes       -> results/figures/score_against_changes.png, .pdf and .csv

PPO and SA start from their layout in place, and have a mark for each computing time (K = 1, 16 and 64, a larger mark for a longer
time). The solvers have one mark, their best layout after 15 minutes; they do not see the layout in place. No method was asked
to change few workstations.
"""
from matplotlib.ticker import MaxNLocator

from experiments.analyse.common import SOLVERS, Case, arguments
from experiments.analyse.moving_cost import redesigns
from flp.plotting import COLOR, INK2, STYLE, plt, save_figure
from flp.results import write_csv
from flp.settings import CHANGES, EPISODES, SIZES, TIME_LIMIT

MARKS = {'ppo': ('PPO', 'o'), 'sa': ('SA, same time', 's'), 'gurobi': ('Gurobi, 15 minutes', 'D'), 'highs': ('HiGHS, 15 minutes', '^')}
AREA = {1: 12, 16: 28, 64: 60}
ROW = {'FM': 'quantity changes', 'VM': 'product mix changes'}


def points(results, change, n):
    """{method: [(workstations changed, score), ...]}"""
    case, out = Case(results, change, n), {}
    for method in ('ppo', 'sa'):
        out[method] = [(case.table(method, 'current', k, 'changed').mean(), case.score(case.table(method, 'current', k, 'cost').mean(axis=1)))
                       for k in EPISODES]
    for solver in SOLVERS:
        lines = redesigns(results, solver, change, n)
        out[solver] = [(sum(r[3] for r in lines) / len(lines), case.score(case.solver_cost(solver, TIME_LIMIT)))]
    return out


def main(results):
    found = {(n, change): points(results, change, n) for change in CHANGES for n in SIZES}
    path = results / 'figures' / 'score_against_changes'
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(CHANGES), len(SIZES), figsize=(6.85, 4.3), sharex='col', sharey=True, layout='constrained')
        for row, change in zip(axes, CHANGES):
            for ax, n in zip(row, SIZES):
                for method, (label, marker) in MARKS.items():
                    x, y = zip(*found[n, change][method])
                    area = list(AREA.values()) if len(x) > 1 else 34
                    ax.plot(x, y, color=COLOR[method], linewidth=1, zorder=2)
                    ax.scatter(x, y, s=area, marker=marker, color=COLOR[method], edgecolor='white', linewidth=0.7, label=label, zorder=3)
                ax.set_xlim(0, n)
                ax.set_ylim(87.5, 103.5)
                ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
                if change == CHANGES[0]:
                    ax.set_title(f'{n} workstations', fontsize=9)
                else:
                    ax.set_xlabel('workstations changed', fontsize=8.5)
            row[0].set_ylabel(f'{ROW[change]}\nscore', fontsize=8.5, color=INK2)
        for k, xy in zip(EPISODES, found[9, 'FM']['ppo']):
            axes[0][1].annotate(f'K = {k}', xy, xytext=(-6, 0), textcoords='offset points', ha='right', va='center', fontsize=7.5, color=INK2)
        fig.legend(*axes[0][0].get_legend_handles_labels(), loc='outside lower center', ncol=4, fontsize=8.5, handletextpad=0.2)
        save_figure(fig, path)
    write_csv(path.with_suffix('.csv'), [dict(workstations=n, change=change, method=MARKS[method][0], changed=round(x, 4), score=round(y, 3))
                                         for (n, change), methods in found.items() for method, values in methods.items() for x, y in values])
    print(f'figure: {path}.png, .pdf and .csv')


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
