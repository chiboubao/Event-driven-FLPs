"""
Figure: one real decision of the policy. The 99 possible actions at 9 workstations, for the layout in place and the new demand
of the figure of one redesign (redesign.py): the saving that the policy receives for each action, and the probability that it
gives to it.

  python -m experiments.figures.decision       -> results/figures/decision.png and .pdf
"""
import numpy as np
import torch
from matplotlib.ticker import MultipleLocator

from experiments.analyse.common import arguments
from experiments.figures.redesign import N, layouts
from flp.methods.ppo.policy import load_policy
from flp.plotting import AXIS, EMPTY, INK, INK2, STYLE, plt, save_figure
from flp.settings import MODELS, POLICY, case_name

SHOWN = -13                                  # actions that lose more than 13% are counted, not shown
KINDS = {'swap': ('exchange two sites', 'o', INK2), 'shape': ('change a shape', 's', 'white'), 'turn': ('rotate', '^', EMPTY)}
NAMES = {'U_shape': 'U', 'U_shape_prime': 'U′', 'L_shape': 'L', 'L_shape_prime': 'L′', 'I_shape': 'I'}


def short_name(env, a):
    kind, m, x = env.actions[a]
    if kind == 'swap':
        return f'exchange W{m + 1} and W{x + 1}'
    if kind == 'turn':
        return f"rotate W{m + 1} {'clockwise' if x == 1 else 'back'}"
    return f"W{m + 1} to {NAMES[env.action_names[a].split(': ')[1]]} shape"


def main(results):
    env, _, after, in_place, _ = layouts(results)
    policy, _ = load_policy(MODELS / 'ppo' / case_name(POLICY, N, 0) / 'model.pt')
    observation = torch.as_tensor(env.reset(after, start=in_place))[None]
    with torch.no_grad():
        probability = 100 * policy.policy(observation, torch.as_tensor(env.action_mask())[None]).probs[0].numpy()
    saving = 100 * env.savings()
    first, largest = int(probability.argmax()), int(saving.argmax())
    print(f'most probable: {env.action_names[first]}, {probability[first]:.0f}%, saving {saving[first]:+.1f}%; '
          f'largest saving: {env.action_names[largest]}, {probability[largest]:.0f}%, saving {saving[largest]:+.1f}%')
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.6, 2.9), layout='constrained')
        ax.axvline(0, color=AXIS, linewidth=1)
        for kind, (label, marker, face) in KINDS.items():
            chosen = [a for a in range(env.n_actions) if env.actions[a][0] == kind and saving[a] >= SHOWN]
            ax.scatter(saving[chosen], probability[chosen], s=26, marker=marker, facecolor=face, edgecolor=INK, linewidth=0.7, label=label, zorder=3, clip_on=False)
        for a in {first, *np.argsort(-probability)[:4].tolist(), *([largest] if saving[largest] > 1e-9 else [])}:
            ax.annotate(short_name(env, a), (saving[a], probability[a]), xytext=(-7, 0), textcoords='offset points',
                        ha='right', va='center', fontsize=8, color=INK)
        hidden = saving < SHOWN
        ax.text(0.02, 0.44, f'{hidden.sum()} other actions lose more than {-SHOWN}%:\nprobability below {max(0.1, np.ceil(10 * probability[hidden].max()) / 10):.1f}% each',
                transform=ax.transAxes, fontsize=8, color=INK2, linespacing=1.4)
        ax.set_xlabel('estimated saving of the action (% of the default cost)', fontsize=8.5)
        ax.set_ylabel('probability given by the policy (%)', fontsize=8.5)
        ax.set_xlim(SHOWN - 0.5, saving.max() + 1)
        ax.set_ylim(0, 1.05 * probability.max())
        ax.xaxis.set_major_locator(MultipleLocator(4))
        ax.legend(loc='upper left', fontsize=8, handletextpad=0.2)
        save_figure(fig, results / 'figures' / 'decision')


if __name__ == '__main__':
    main(arguments(__doc__).parse_args().results)
