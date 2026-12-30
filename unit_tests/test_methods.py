"""The three methods: PPO, simulated annealing and the MILP."""
import tempfile
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from experiments.test.test_ppo_and_sa import draws_of
from flp.methods.enumeration import canonical_layouts, optimum
from flp.methods.milp.model import canonical_rows, canonical_rule
from flp.methods.milp.solvers import solve_milp
from flp.methods.ppo.network import PolicyValueNetwork
from flp.methods.ppo.policy import load_policy, redesign, save_policy
from flp.methods.ppo.training import train
from flp.methods.simulated_annealing import simulated_annealing
from flp.problem.demand_changes import DemandChangeEnv
from flp.problem.environment import CONFIGS_PER_SITE, FLPEnv
from flp.problem.scenarios import load_set, period_demands
from flp.results import period_name, ppo_and_sa_path, read_csv, solutions
from flp.settings import CHANGES, MODELS, POLICY, PPO, RESULTS, SIZES, case_name


# -------------------------------------------------------------------------------------------------- PPO
def test_network_shares_its_weights():
    """If the workstations are renamed, the scores of the actions are renamed in the same way."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    for n in (4, 9):
        env = DemandChangeEnv(n, canonical=False, seed=1)
        model = PolicyValueNetwork(n)
        for p in model.parameters():
            torch.nn.init.normal_(p, std=0.3)
        pairs = list(combinations(range(n), 2))
        index = {p: i for i, p in enumerate(pairs)}

        def rename_actions(values, order):
            swap = [values[7 * n + index[tuple(sorted((order[a], order[b])))]] for a, b in pairs]
            return np.concatenate((values[:7 * n].reshape(n, 7)[order].ravel(), swap))

        def rename(obs, order):
            squares = obs[4 * n:4 * n + 3 * n * n].reshape(3, n, n)[:, order][:, :, order]
            return np.concatenate((obs[:4 * n].reshape(n, 4)[order].ravel(), squares.ravel(), obs[4 * n + 3 * n * n:][:3],
                                   rename_actions(obs[-env.n_actions:], order))).astype(np.float32)

        mask = torch.ones(1, env.n_actions, dtype=torch.bool)
        for _ in range(10):
            obs = env.step(int(rng.integers(env.n_actions)))[0]
            order = rng.permutation(n)
            with torch.no_grad():
                a, value_a = model.policy_and_value(torch.as_tensor(obs)[None], mask)
                b, value_b = model.policy_and_value(torch.as_tensor(rename(obs, order))[None], mask)
            assert np.abs(rename_actions(a.logits[0].numpy(), order) - b.logits[0].numpy()).max() < 1e-3
            assert abs(float(value_a - value_b)) < 1e-3


def test_short_training():
    """Trains, saves, loads again, and gives the same layout before and after."""
    small = dict(PPO, n_envs=8, n_steps=64, n_minibatches=4)
    model, log = train(lambda s: DemandChangeEnv(4, 'FM', episode_length=20, seed=s), 1024, 0.1, verbose=False, **small)
    assert [r['steps'] for r in log] == [512, 1024]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'model.pt'
        save_policy(model, path, dict(workstations=4, d_model=64, n_layers=3, n_heads=4))
        loaded, _ = load_policy(path)
    env, demand = FLPEnv(4, episode_length=20), load_set(4, 'FM')[0][1]['demands'][0]
    a, b = redesign(model, env, demand, 1), redesign(loaded, env, demand, 1)
    assert a[0] == b[0] and np.array_equal(a[1], b[1]) and a[0] == env.cost_of(a[1])


def test_policy_never_goes_back():
    """With no_return, the layouts of an episode are all different, also up to symmetry."""
    model, config = load_policy(MODELS / 'ppo' / case_name('VM', 9, 0) / 'model.pt')
    env, visited = FLPEnv(9, episode_length=config['episode_length']), []
    step = env.step

    def watched(action):
        out = step(action)
        visited.append(env.canonicalize(env.layout).tobytes())
        return out
    env.step = watched                                     # one episode uses this environment itself
    for no_return, different in ((True, True), (False, False)):
        visited.clear()
        redesign(model, env, load_set(9, 'VM')[0][1]['demands'][1], 1, no_return=no_return)
        assert (len(set(visited)) == len(visited) == config['episode_length']) == different


def test_policies_give_the_results_of_the_paper():
    """The stored policies give again the costs and layouts of results/raw/ppo_and_sa/ (first scenario of each kind of change)."""
    for n, episodes in ((4, (1, 16, 64)), (9, (1, 16)), (16, (1,))):
        for change in CHANGES:
            model, config = load_policy(MODELS / 'ppo' / case_name(POLICY, n, 0) / 'model.pt')
            env = FLPEnv(n, episode_length=config['episode_length'])
            index, s = load_set(n, change)[0]
            stored = {(r['episodes'], r['period']): (float(r['cost']), r['layout']) for r in read_csv(ppo_and_sa_path(RESULTS, change, n, 0))
                      if (r['scenario'], r['method'], r['start']) == (s['name'], 'ppo', 'current')}
            for k in episodes:
                layout = None
                for period, demand in enumerate(s['demands']):
                    torch.manual_seed(draws_of(0, k, index, period, 'current'))
                    cost, layout = redesign(model, env, demand, k, layout, (s['name'], period))
                    assert (cost, ' '.join(map(str, layout))) == stored[str(k), str(period + 1)]


# ---------------------------------------------------------------------------------- simulated annealing
def test_simulated_annealing():
    env = FLPEnv(4, lookahead=False, seed=0)
    for demand in list(period_demands(4).values())[1:40:13]:
        start = env.random_layout()
        env.set_demand(demand)
        first = env.cost_of(start)
        cost, layout, _ = simulated_annealing(env, demand, 0.2, 0.02, iterations=300, start=start)
        assert cost <= first and abs(cost - env.cost_of(layout)) < 1e-9
        assert simulated_annealing(env, demand, 0.2, 0.02, iterations=300, start=start)[0] == cost
        best = min(simulated_annealing(env, demand, 0.2, 0.02, iterations=8000, seed=s)[0] for s in range(3))
        assert abs(best - optimum(env, demand)[0]) < 1e-9
    begin = time.perf_counter()
    simulated_annealing(env, demand, 0.2, 0.02, seconds=0.2)
    assert 0.2 <= time.perf_counter() - begin < 1.0        # the limit is generous, for a busy computer


# ------------------------------------------------------------------------------------------------- MILP
def kept_by_the_model(env, layouts):
    """Layouts that satisfy the symmetry rule of the MILP."""
    ok = canonical_rule(env)[0][layouts[:, 0]].copy()
    for cols, vals, limit in canonical_rows(env):
        weight = np.zeros((env.n, len(env.rank)))
        for (m, c), v in zip(cols, vals):
            weight[m, c] += v
        ok &= weight[np.arange(env.n), layouts].sum(axis=1) <= limit + 1e-9
    return ok


def test_symmetry_rule_keeps_one_layout_in_eight():
    """The MILP keeps exactly one of the 8 images of a layout: the canonical layout of the environment."""
    env = FLPEnv(4, lookahead=False)
    assert len(canonical_layouts(env)) == 480_000 and kept_by_the_model(env, canonical_layouts(env)).all()
    rng = np.random.default_rng(0)
    for n in (4, 9, 16):
        env = FLPEnv(n, lookahead=False)
        sites = rng.permuted(np.tile(np.arange(n), (20000, 1)), axis=1)
        layouts = sites * CONFIGS_PER_SITE + rng.integers(0, CONFIGS_PER_SITE, (20000, n))
        # layouts whose first workstations are not changed by a mirror (3 x 3 grid): the case where workstation 2, 3, ... decide
        axis = [np.flatnonzero(g == np.arange(len(g))) for g in env.symmetric[1:]]
        for layout in layouts[:5000] if any(map(len, axis)) else ():
            fixed = axis[rng.choice([i for i, a in enumerate(axis) if len(a)])]
            for m in range(rng.integers(1, 4)):
                c = int(rng.choice(fixed))
                other = int(np.flatnonzero(layout // CONFIGS_PER_SITE == c // CONFIGS_PER_SITE)[0])
                layout[other] = layout[m] // CONFIGS_PER_SITE * CONFIGS_PER_SITE + layout[other] % CONFIGS_PER_SITE
                layout[m] = c
        kept = np.array([kept_by_the_model(env, image) for image in env.symmetric[:, layouts]])
        assert (kept.sum(axis=0) == 1).all()
        for i in range(0, 20000, 100):
            assert kept_by_the_model(env, env.canonicalize(layouts[i])[None])[0]


def test_milp_finds_the_optimum():
    """HiGHS (and Gurobi, if it is installed with a licence) = enumeration, with and without the symmetry rule."""
    env, solvers = FLPEnv(4, lookahead=False), ['highs']
    demands = list(period_demands(4).values())
    try:
        solve_milp(env, demands[0], 'gurobi')
        solvers.append('gurobi')
    except Exception as error:                             # not installed, or no licence
        print('    Gurobi not tested:', type(error).__name__)
    for demand in demands[2:200:70]:
        best = optimum(env, demand)[0]
        for solver in solvers:
            for symmetry in (True, False):
                r = solve_milp(env, demand, solver, symmetry=symmetry)
                assert r['status'] == 'optimal' and abs(r['cost'] - best) < 1e-6


def test_stored_layouts():
    """The stored layouts of PPO and simulated annealing have the stored costs (first trained model)."""
    for n in SIZES:
        env, demands = FLPEnv(n, lookahead=False), period_demands(n)
        for change in CHANGES:
            for r in read_csv(ppo_and_sa_path(RESULTS, change, n, 0)):
                env.set_demand(demands[change, period_name(r)])
                layout = np.array(r['layout'].split(), dtype=int)
                assert sorted(layout // CONFIGS_PER_SITE) == list(range(n)) and abs(env.cost_of(layout) - float(r['cost'])) < 1e-6


def test_stored_solutions():
    """The stored layouts of both solvers have the stored costs, and no cost is below a bound proven by the other solver."""
    for n in SIZES:
        env, demands = FLPEnv(n, lookahead=False), period_demands(n)
        for change in CHANGES:
            found = {s: solutions(RESULTS, s, change, n) for s in ('highs', 'gurobi')}
            for name in found['highs']:
                env.set_demand(demands[change, name])
                entries = [found[s][name] for s in found]
                assert all(abs(env.cost_of(np.array(e['layout'])) - e['cost']) < 1e-6 for e in entries)
                assert min(e['cost'] for e in entries) >= max(e['bound'] for e in entries) - 1e-3
