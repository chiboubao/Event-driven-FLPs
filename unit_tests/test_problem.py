"""The problem: distances, symmetries, cost, actions, demand changes and scenario files."""
import json

import numpy as np
from scipy.optimize import linprog

from flp.plotting import pieces_of_aisle, plot_graph, plt, traffic
from flp.problem.demand_changes import DemandChangeEnv, apply_change, demand_of, random_mix
from flp.problem.empty_travel import solve_transport
from flp.problem.environment import FLPEnv, next_keys
from flp.problem.geometry import point_key
from flp.problem.scenarios import make_set
from flp.settings import CHANGES, DATA, INTENSITIES, QUANTITY, SIZES, case_name


def random_demand(n, rng):
    return demand_of(random_mix(n, rng), n)


def test_empty_travel_is_optimal():
    """Same optimum as a general linear programming solver."""
    rng = np.random.default_rng(0)
    for _ in range(40):
        nw, nb = rng.integers(1, 8, size=2)
        c = rng.integers(0, 30, size=(nw, nb)) / 2
        supply = rng.integers(1, 40, size=nw).astype(float)
        need = rng.multinomial(int(supply.sum()) - nb, np.ones(nb) / nb) + 1.0 if supply.sum() >= nb else None
        if need is None:
            continue
        cost, flow = solve_transport(c, supply, need)
        rows = [np.kron(np.eye(nw)[w], np.ones(nb)) for w in range(nw)] + [np.kron(np.ones(nw), np.eye(nb)[b]) for b in range(nb)]
        assert abs(cost - linprog(c.ravel(), A_eq=np.array(rows), b_eq=np.concatenate((supply, need))).fun) < 1e-6
        assert np.allclose(flow.sum(1), supply) and np.allclose(flow.sum(0), need) and abs((c * flow).sum() - cost) < 1e-6


def test_symmetric_layouts_have_the_same_cost():
    rng = np.random.default_rng(1)
    for n in SIZES:
        env = FLPEnv(n, seed=1)
        assert len(env.symmetric) == 8
        for _ in range(20):
            layout = env.random_layout()
            env.set_demand(random_demand(n, rng))
            costs = [env.cost_of(image) for image in env.symmetric[:, layout]]
            assert max(costs) - min(costs) < 1e-9
            assert all(np.array_equal(env.canonicalize(image), env.canonicalize(layout)) for image in env.symmetric[:, layout])
            assert all(env.count_changes(layout, image) == (0, 0) for image in env.symmetric[:, layout])


def test_actions():
    """All actions at once = one by one; a layout always has one workstation per site; the savings are lower bounds."""
    rng = np.random.default_rng(2)
    for n in SIZES:
        env = FLPEnv(n, canonical=False, seed=2)
        env.reset(random_demand(n, rng), start=env.random_layout())
        together, savings = env.all_next_layouts(env.layout), env.savings()
        for a in range(env.n_actions):
            new = env.apply_action(env.layout, a)
            assert np.array_equal(new, together[a]) and sorted(new // 20) == list(range(n))
            assert (env.cost - env.cost_of(new)) / env.default_cost >= savings[a] - 1e-9


def test_keys_recognise_a_layout():
    """Two layouts have the same key if, and only if, they are symmetric images of each other."""
    for n in SIZES:
        env = FLPEnv(n, seed=7)
        keys = {}
        for _ in range(300 if n > 4 else 3000):
            layout = env.random_layout()
            assert len({env.key(image) for image in env.symmetric[:, layout]}) == 1
            keys.setdefault(env.key(layout), set()).add(env.canonicalize(layout).tobytes())
        assert all(len(layouts) == 1 for layouts in keys.values())
        env.reset(random_demand(n, np.random.default_rng(7)), start=layout)
        assert next_keys([env, env])[1].tolist() == [env.key(env.apply_action(env.layout, a)) for a in range(env.n_actions)]


def test_plotted_trips_give_the_cost():
    """In the plots of a layout, every trip follows a shortest path: trips x length = cost."""
    rng = np.random.default_rng(6)
    for n in SIZES:
        env = FLPEnv(n, seed=6)
        for _ in range(20):
            layout = env.random_layout()
            env.set_demand(random_demand(n, rng))
            pieces = traffic(env, layout)
            assert abs(sum((abs(a[0] - b[0]) + abs(a[1] - b[1])) * sum(trips) for (a, b), trips in pieces.items()) - env.cost_of(layout)) < 1e-6


def test_display_shows_every_point():
    """The display of the environment has each pickup and delivery point once, and its distances add up to the length of the aisles."""
    rng = np.random.default_rng(8)
    for n in (4, 9):
        env = FLPEnv(n, seed=8)
        for _ in range(5):
            env.reset(random_demand(n, rng), start=env.random_layout())
            fig, ax = plt.subplots()
            plot_graph(ax, env, env.layout)
            shown = [name for text in ax.texts for name in text.get_text().split('\n') if name[0] in 'PD']
            plt.close(fig)
            points, aisles = env.points(env.layout), 2 * (env.workshop.xmax - env.workshop.xmin) * (n ** 0.5 + 1)
            assert sorted(shown) == sorted(points)
            nodes = [*env.workshop.corner_at, *{point_key(xy) for xy in points.values()}]
            assert sum(length for *_, length in pieces_of_aisle(env, nodes)) == aisles
        image = env.render()
        assert image.ndim == 3 and image.shape[2] == 3 and image.std() > 0


def test_larger_workshops():
    """The environment also has workshops of 25, 36 and 49 workstations, with the same rules."""
    rng = np.random.default_rng(9)
    for n in (25, 36, 49):
        env = FLPEnv(n, lookahead=False, seed=9)
        assert env.n_actions == 7 * n + n * (n - 1) // 2 and len(env.symmetric) == 8
        env.reset(random_demand(n, rng), start=env.random_layout())
        costs, total = [env.cost_of(image) for image in env.symmetric[:, env.layout]], 0.0
        assert max(costs) - min(costs) < 1e-9
        for _ in range(20):
            total += env.step(int(rng.integers(env.n_actions)))[1]
        assert abs(total - (env.start_cost - env.cost) / env.default_cost) < 1e-9


def test_rewards_add_up_to_the_cost_removed():
    rng = np.random.default_rng(3)
    for change in CHANGES:
        env = DemandChangeEnv(9, change, episode_length=15, seed=3)
        for _ in range(8):
            routes, best, period = [p[0] for p in env.products], env.best_layout, env.period
            total, done = 0.0, False
            while not done:
                _, reward, done = env.step(int(rng.integers(env.n_actions)))
                total += reward
            assert abs(total - (env.start_cost - env.cost) / env.default_cost) < 1e-9
            best = env.best_layout
            env.reset()
            if env.period > 0:                             # the next period starts from the best layout of this one
                assert env.period == period + 1 and np.array_equal(env.layout, best)
                assert change == 'VM' or [p[0] for p in env.products] == routes


def test_forbidden_overlaps():
    env = FLPEnv(9, allow_overlap=False, canonical=False, seed=4)
    for _ in range(20):
        env.reset(start=env.random_layout())
        assert not env.has_overlap(env.layout)
        expected = [not env.has_overlap(env.apply_action(env.layout, a)) for a in range(env.n_actions)]
        assert env.action_mask().tolist() == expected


def test_demand_changes():
    """FM keeps the products and their routings; VM replaces the stated share; quantities stay in their range."""
    rng = np.random.default_rng(5)
    for n in SIZES:
        for _ in range(100):
            mix = random_mix(n, rng)
            before = json.dumps(mix)
            for intensity, level in INTENSITIES.items():
                new = apply_change(mix, n, rng, 'FM', intensity)
                assert [p[:2] for p in new] == [p[:2] for p in mix]
                for _, nominal, quantity in new:
                    low, high = QUANTITY if level >= 1 else (max(1, nominal * (1 - level) - 1), nominal * (1 + level) + 1)
                    assert low <= quantity <= high
                new = apply_change(mix, n, rng, 'VM', intensity)
                assert 2 <= len(new) <= n
                if level < 1:
                    staying = len(mix) - min(len(mix), max(1, round(level * len(mix))))
                    assert all(p[:2] in [q[:2] for q in mix] for p in new[:staying])
            assert json.dumps(mix) == before               # the mix in place is not modified


def test_scenario_files_can_be_made_again():
    for subset in ('test', 'validation'):
        for n in SIZES:
            for change in CHANGES:
                with open(DATA / f'{subset}_{case_name(change, n)}.json') as f:
                    assert make_set(n, change, subset) == json.load(f)
