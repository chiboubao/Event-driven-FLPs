"""
Figure: the training of the policies, from their logs (models/ppo/*/training_log.csv).

  python -m experiments.figures.training       -> results/figures/training.png and .pdf

One thin line per training (5 random seeds), and their mean. Cost removed = 100 x (1 - cost of the best layout of the episode /
cost of the default layout), mean over the last 200 episodes, on the random demands of the training. The first values are not
zero, because the policy receives the estimated saving of every action.
"""
from pathlib import Path

import numpy as np

from experiments.analyse.common import arguments
from flp.plotting import COLOR, INK2, STYLE, plt, save_figure
from flp.results import read_csv
from flp.settings import MODELS, POLICY, SEEDS, SIZES, case_name


def main(results, models=MODELS):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(SIZES), figsize=(6.85, 2.35), sharey=True, layout='constrained')
        for ax, n in zip(axes, SIZES):
            logs = [read_csv(models / 'ppo' / case_name(POLICY, n, seed) / 'training_log.csv') for seed in SEEDS]
            steps = np.array([float(r['steps']) for r in logs[0]]) / 1e6
            removed = np.array([[100 * (1 - float(r['best_cost_ratio'])) for r in log] for log in logs])
            for line in removed:
                ax.plot(steps, line, color=COLOR['ppo'], linewidth=0.6, alpha=0.35)
            ax.plot(steps, removed.mean(axis=0), color=COLOR['ppo'], linewidth=1.8)
            minutes = np.mean([float(log[-1]['seconds']) for log in logs]) / 60
            ax.set_title(f'{n} workstations', fontsize=9)
            ax.text(0.97, 0.05, f'{minutes:.0f} minutes per training', transform=ax.transAxes, ha='right', fontsize=8, color=INK2)
            ax.set_xlim(0, steps[-1])
            ax.set_xlabel('moves (millions)', fontsize=8.5)
        axes[0].set_ylabel('cost removed (%)', fontsize=8.5)
        axes[0].set_ylim(40, 85)
        save_figure(fig, results / 'figures' / 'training')


if __name__ == '__main__':
    parser = arguments(__doc__)
    parser.add_argument('--models', type=Path, default=MODELS)
    args = parser.parse_args()
    main(args.results, args.models)
