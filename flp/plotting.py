"""
Plots of the real objects of the problem: a layout with its trips, a demand, the training of a policy, and the display of
the environment. Nothing is drawn by hand: every position, trip and cost comes from the environment.
"""
import sys

import matplotlib
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import shortest_path

from flp.problem.geometry import point_key

if 'ipykernel' not in sys.modules:         # the scripts write files; a notebook keeps its own display
    matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

INK, INK2, GRID, AXIS = '#0b0b0b', '#52514e', '#e1e0d9', '#c3c2b7'
COLOR = {'ppo': '#2a78d6', 'sa': '#eb6834', 'gurobi': '#4a3aa7', 'highs': '#1baf7a'}
LOADED, EMPTY, CHANGED, SITE = '#52514e', '#eda100', '#dbe8f9', '#f7f6f2'      # trips; workstations changed or not
TRIPS = LinearSegmentedColormap.from_list('trips', ['#ffffff', '#c9c8c1', LOADED, '#1d1c1a'])
STYLE = {
    'font.family': 'sans-serif', 'font.size': 9, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'axes.titlecolor': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white'}


def save_figure(fig, path):
    """PNG and PDF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix('.png'), dpi=200, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight', metadata={'CreationDate': None})     # the same file every time
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- a layout
def pieces_of_aisle(env, nodes):
    """The pieces of aisle between consecutive nodes: (node, node, length). A node is the key of a position (see point_key)."""
    for axis in (0, 1):
        for line in {key[axis] for key in env.workshop.corner_at}:
            on_line = sorted(k for k in nodes if k[axis] == line)
            for a, b in zip(on_line[:-1], on_line[1:]):
                yield a, b, (abs(a[0] - b[0]) + abs(a[1] - b[1])) / 2


def traffic(env, layout):
    """
    The trips on each piece of aisle, for the current demand of the environment: {(point, point): [loaded, empty]}.
    Every trip follows a shortest path, so the sum of trips x length is the cost of the layout.
    """
    p, d = env.xy[layout, :2], env.xy[layout, 2:]
    nodes = {}
    for xy in [*env.workshop.position.values(), *p, *d]:
        nodes.setdefault(point_key(xy), len(nodes))
    aisles = lil_matrix((len(nodes), len(nodes)))
    for a, b, length in pieces_of_aisle(env, nodes):
        aisles[nodes[a], nodes[b]] = aisles[nodes[b], nodes[a]] = length
    before = shortest_path(aisles.tocsr(), directed=False, return_predecessors=True)[1]

    trips = [(p[i], d[j], env.demand[i, j], 0) for i, j in zip(*np.nonzero(env.demand))]
    flow = env._empty_travel(env.pickup[layout], env.delivery[layout])[1]
    if flow is not None:
        trips += [(d[env._frees[w]], p[env._needs[b]], flow[w, b], 1) for w, b in zip(*np.nonzero(flow > 1e-9))]
    points, out = list(nodes), {}
    for start, end, number, kind in trips:
        a, b = nodes[point_key(start)], nodes[point_key(end)]
        while b != a:
            previous = before[a, b]
            out.setdefault(tuple(sorted((points[previous], points[b]))), [0.0, 0.0])[kind] += number
            b = previous
    pieces = {((a[0] / 2, a[1] / 2), (b[0] / 2, b[1] / 2)): n for (a, b), n in out.items()}
    cost = sum((abs(a[0] - b[0]) + abs(a[1] - b[1])) * sum(n) for (a, b), n in pieces.items())
    assert abs(cost - env.cost_of(layout)) < 1e-6 * max(1, cost), 'the trips must give the cost of the layout'
    return pieces


def _inside(env, site, x, y, depth):
    """The position reached from a point of the border of a site by going straight in."""
    corners = np.array([env.workshop.position[c] for c in env.workshop.corners[site]])
    (x0, y0), (x1, y1) = corners.min(0), corners.max(0)
    inward = lambda value, low, high: value + depth * (int(value == low) - int(value == high))
    return inward(x, x0, x1), inward(y, y0, y1)


def plot_layout(ax, env, layout, title='', changed=(), scale=None):
    """
    The sites, the workstations with their pickup point (dot) and delivery point (square), and the trips for the current
    demand: dark = loaded, yellow = empty. The width of a line is the number of trips, so its area is a cost.
    changed: workstations with a coloured site. scale: width of one trip, to compare several layouts (see trip_width).
    """
    shop = env.workshop
    ax.set_xlim(shop.xmin - 0.35, shop.xmax + 0.35)
    ax.set_ylim(shop.ymin - 0.35, shop.ymax + 0.35)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=9, color=INK, linespacing=1.35)
    box, inches = ax.get_position(), ax.figure.get_size_inches()
    unit = 72 * min(box.width * inches[0] / np.ptp(ax.get_xlim()), box.height * inches[1] / np.ptp(ax.get_ylim()))
    for m, c in enumerate(layout):
        site = env.decode(c)[0]
        corners = np.array([shop.position[k] for k in shop.corners[site]])
        x, y = corners.min(0)
        ax.add_patch(Rectangle((x, y), *np.ptp(corners, axis=0), facecolor=CHANGED if m in changed else SITE, edgecolor=AXIS, linewidth=0.8, zorder=1))
        ax.text(*corners.mean(0), f'W{m + 1}', ha='center', va='center', fontsize=min(11, 0.55 * unit), color=INK, zorder=5)
        for (px, py), marker, face in ((env.xy[c, :2], 'o', INK), (env.xy[c, 2:], 's', 'white')):
            qx, qy = _inside(env, site, px, py, 0.62)
            ax.plot([px, qx], [py, qy], color=INK, linewidth=0.6, zorder=3)
            ax.scatter([qx], [qy], s=(0.27 * unit) ** 2, marker=marker, facecolor=face, edgecolor=INK, linewidth=0.7, zorder=4)
    scale = trip_width([(env.demand, layout)], env) if scale is None else scale
    for (a, b), (loaded, empty) in traffic(env, layout).items():
        for number, color, side in ((loaded, LOADED, 1), (empty, EMPTY, -1)):
            if number:                                     # the two kinds of trips are on each side of the aisle
                w = side * scale * number
                size = (b[0] - a[0], w) if a[1] == b[1] else (w, b[1] - a[1])
                ax.add_patch(Rectangle(a, *size, facecolor=color, edgecolor='none', zorder=2))


def trip_width(cases, env, widest=0.44):
    """Width of one trip such that the busiest aisle of all these [(demand, layout), ...] has the width `widest`."""
    most = 1.0
    for demand, layout in cases:
        env.set_demand(demand)
        most = max([most, *(max(n) for n in traffic(env, layout).values())])
    return widest / most


# ------------------------------------------------------------------------------- display of the environment
def plot_graph(ax, env, layout):
    """
    The workshop as a graph, as the environment sees it. The numbers are the distances on the aisles.
      green   corner of a site                     blue     reference corner of a workstation: it gives the orientation
      red     pickup (P) or delivery (D) point     purple   points of two workstations at the same place, distance 0
    Circles and texts follow the size of the workshop. Two different points are at least 0.5 apart, so the circles never overlap.
    """
    shop, spots, size = env.workshop, {}, 0.45                                 # size: diameter of a circle, in units of distance
    for name, xy in env.points(layout).items():
        spots.setdefault(point_key(xy), []).append(name)
    ax.set_xlim(shop.xmin - 0.5, shop.xmax + 0.5)
    ax.set_ylim(shop.ymin - 0.5, shop.ymax + 0.5)
    ax.set_aspect('equal')
    ax.axis('off')
    box, inches = ax.get_position(), ax.figure.get_size_inches()
    unit = 72 * min(box.width * inches[0] / np.ptp(ax.get_xlim()), box.height * inches[1] / np.ptp(ax.get_ylim()))
    for a, b, length in pieces_of_aisle(env, [*shop.corner_at, *spots]):
        (x1, y1), (x2, y2) = np.array(a) / 2, np.array(b) / 2                  # keys are 2 x coordinates
        ax.plot([x1, x2], [y1, y2], color='grey', linewidth=0.08 * unit, zorder=1)
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
        if length < 1:                                                         # no room between the circles: beside the aisle
            x, y = (x + 0.5, y) if x1 == x2 else (x, y + 0.45)
        ax.text(x, y, f'{length:g}', ha='center', va='center', fontsize=0.23 * unit, zorder=2,
                bbox=dict(boxstyle='square,pad=0.1', facecolor='white', edgecolor='none'))
    references = {env.configurations[c][1] for c in layout}
    circles = [(xy, [corner], 'blue' if corner in references else 'green') for corner, xy in shop.position.items()]
    circles += [((x / 2, y / 2), names, 'red' if len(names) == 1 else 'purple') for (x, y), names in spots.items()]
    for (x, y), names, color in circles:
        ax.scatter([x], [y], s=(size * unit) ** 2, color=color, linewidths=0, zorder=3)
        largest = size * unit / np.hypot(0.72 * max(map(len, names)), 1.15 * len(names))      # largest text that fits in the circle
        ax.text(x, y, '\n'.join(names), ha='center', va='center_baseline' if len(names) == 1 else 'center', color='white',
                fontsize=min(largest, 0.45 * size * unit), linespacing=1.0, zorder=4)


def picture(env, layout, path=None, dpi=80):
    """plot_graph with the cost of the layout for the current demand, as an image (height x width x 3); saved if a path is given."""
    side = min(8.5, 4 + 1.4 * np.sqrt(env.n))
    fig = plt.figure(figsize=(side, side), dpi=dpi)
    plot_graph(fig.add_axes((0, 0, 1, 0.93)), env, layout)
    fig.text(0.5, 0.965, f'Cost: {env.cost_of(layout):,.0f}', ha='center', va='center', fontsize=22)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    if path is not None:
        fig.savefig(path)
    plt.close(fig)
    return image


# ---------------------------------------------------------------------------------------------- a demand
def plot_demand(ax, demand, title='', most=None):
    """Loaded trips from each workstation (line) to each other one (column)."""
    n, edges = len(demand), np.arange(len(demand) + 1) - 0.5
    ax.pcolormesh(edges, edges, demand, cmap=TRIPS, vmin=0, vmax=most or demand.max(), edgecolors=GRID, linewidth=0.5)
    ax.invert_yaxis()
    ax.set_aspect('equal')
    for i, j in zip(*np.nonzero(demand)):
        dark = demand[i, j] > 0.45 * (most or demand.max())
        ax.text(j, i, f'{demand[i, j]:.0f}', ha='center', va='center', fontsize=7, color='white' if dark else INK)
    ax.set_xticks(range(n), [f'W{i + 1}' for i in range(n)], fontsize=7)
    ax.set_yticks(range(n), [f'W{i + 1}' for i in range(n)], fontsize=7)
    ax.grid(False)
    ax.tick_params(length=0, pad=2)
    for side in ax.spines.values():
        side.set(visible=True, color=AXIS)
    ax.set_title(title, fontsize=9, color=INK, linespacing=1.35)


# -------------------------------------------------------------------------------------------- a training
def plot_training(log, path, title=''):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout='constrained')
        steps = [r['steps'] for r in log]
        axes[0].plot(steps, [r['episode_return'] for r in log], color=COLOR['ppo'])
        axes[0].set_ylabel('mean return of an episode')
        axes[1].plot(steps, [r['best_cost_ratio'] for r in log], color=COLOR['ppo'], label='best layout of the episode')
        axes[1].plot(steps, [r['final_cost_ratio'] for r in log], color=COLOR['sa'], label='last layout of the episode')
        axes[1].set_ylabel('cost / cost of the default layout')
        axes[1].legend()
        for ax in axes:
            ax.set_xlabel('training steps')
        fig.suptitle(title, fontsize=10)
        save_figure(fig, path)
