"""
Figure: the 20 configurations of a workstation in its site, 5 shapes x 4 orientations.

  python -m experiments.figures.configurations       -> results/figures/configurations.png and .pdf

The positions of the pickup point and of the delivery point are those of the environment (flp/problem/geometry.py). The arrow
is the way of the products through the workstation: each point leads straight to the middle of the site.
"""
import numpy as np
from matplotlib.lines import Line2D

from experiments.analyse.common import arguments
from flp.plotting import AXIS, INK, INK2, SITE, STYLE, plt, save_figure
from flp.problem.environment import FLPEnv
from flp.problem.geometry import SHAPES

NAMES = {'U_shape': 'U', 'U_shape_prime': 'U′', 'L_shape': 'L', 'L_shape_prime': 'L′', 'I_shape': 'I'}


def turn_of(shop, corner):
    """Clockwise rotation (degrees) between the first reference corner of the first site and this one."""
    centre = np.mean([shop.position[c] for c in shop.corners[0]], axis=0)
    angle = lambda c: np.degrees(np.arctan2(*(np.array(shop.position[c]) - centre)))       # from the vertical, clockwise
    return round(angle(corner) - angle(shop.corners[0][0])) % 360


def main(results):
    shop = FLPEnv(4, lookahead=False).workshop                      # the site is the same in every workshop
    corners = np.array([shop.position[c] for c in shop.corners[0]])
    low, high = corners.min(0), corners.max(0)
    with plt.rc_context({**STYLE, 'axes.grid': False}):
        fig, axes = plt.subplots(4, 5, figsize=(5.1, 4.55))
        fig.subplots_adjust(left=0.09, right=0.99, top=0.93, bottom=0.085, wspace=0.12, hspace=0.12)
        for row, corner in zip(axes, shop.corners[0]):
            for ax, shape in zip(row, SHAPES):
                p, d = map(np.array, shop.pickup_delivery(0, corner, shape))
                ax.add_patch(plt.Rectangle(low, *(high - low), facecolor=SITE, edgecolor=AXIS, linewidth=1))
                middle = (low + high) / 2                           # from D straight in, across the middle, and out at P
                inward = [np.where((q == low) | (q == high), middle, q) for q in (d, p)]
                ax.plot(*zip(d, *inward), color=INK2, linewidth=1.1, solid_joinstyle='round', zorder=2)
                ax.annotate('', p, inward[1], arrowprops=dict(arrowstyle='-|>', color=INK2, linewidth=1.1, shrinkA=0, shrinkB=3, mutation_scale=8), zorder=2)
                ax.scatter(*d, s=34, marker='s', facecolor='white', edgecolor=INK, linewidth=1, zorder=3, clip_on=False)
                ax.scatter(*p, s=34, marker='o', facecolor=INK, edgecolor=INK, linewidth=1, zorder=3, clip_on=False)
                ax.set_xlim(low[0] - 0.25, high[0] + 0.25)
                ax.set_ylim(low[1] - 0.25, high[1] + 0.25)
                ax.set_aspect('equal')
                ax.set_xticks([])
                ax.set_yticks([])
                for side in ax.spines.values():
                    side.set_visible(False)
                if corner == shop.corners[0][0]:
                    ax.set_title(f'{NAMES[shape]} shape', fontsize=9, color=INK)
            row[0].set_ylabel(f'{turn_of(shop, corner)}°', rotation=0, ha='right', va='center', fontsize=9, color=INK2, labelpad=6)
        fig.legend(handles=[Line2D([], [], marker='s', color=INK, markerfacecolor='white', linewidth=0, markersize=5.5, label='delivery point (loads arrive)'),
                            Line2D([], [], marker='o', color=INK, linewidth=0, markersize=5.5, label='pickup point (loads leave)')],
                   loc='lower center', ncol=2, fontsize=8.5, handletextpad=0.3)
        save_figure(fig, results / 'figures' / 'configurations')


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
