"""
Simulated annealing, with the moves and the cost function of PPO.

At each iteration, one action is drawn uniformly. The new layout is accepted if it is not dearer, or else with the
probability exp(-increase / (T x cost of the default layout)). T falls geometrically from t_start to t_end over the
time given, or over a number of iterations.
"""
import time

import numpy as np


def simulated_annealing(env, demand, t_start, t_end, seconds=None, iterations=None, start=None, seed=0):
    """
    Give either `seconds` (the comparison at equal time) or `iterations` (a result that does not depend on the computer).
    start: layout in place (default: the default layout). Returns (cost, layout, iterations done).
    """
    assert (seconds is None) != (iterations is None), 'give seconds or iterations'
    rng = np.random.default_rng(seed)
    begin = time.perf_counter()
    env.set_demand(demand, ('sa', np.asarray(demand).tobytes()))
    layout = env.default_layout.copy() if start is None else np.array(start)
    cost = env.cost_of(layout)
    scale = max(env.cost_of(env.default_layout), 1e-9)
    best, best_layout = cost, layout.copy()
    i, progress = 0, 0.0
    while True:
        if iterations is not None:
            if i == iterations:
                break
            progress = i / max(iterations - 1, 1)
        elif i % 25 == 0:                                  # the clock is read every 25 iterations
            progress = (time.perf_counter() - begin) / max(seconds, 1e-9)
            if progress >= 1.0:
                break
        i += 1
        temperature = t_start * (t_end / t_start) ** progress
        new = env.apply_action(layout, int(rng.integers(env.n_actions)))
        if env.is_forbidden(new):
            continue
        new_cost = env.cost_of(new)
        if new_cost <= cost or rng.random() < np.exp((cost - new_cost) / (scale * temperature)):
            layout, cost = new, new_cost
            if cost < best - 1e-9:
                best, best_layout = cost, layout.copy()
    return float(best), best_layout, i
