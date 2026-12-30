"""
Unexpected demand changes, and the training environment that produces them.

A product is [route, nominal quantity, current quantity]. Its route visits 2 to 4 different workstations. A
product mix has 2 to N products (N workstations). The demand adds the quantity of each product to every
consecutive pair of its route.

  intensity   FM: quantity changes                        VM: product mix changes
  low         every quantity = nominal x U[0.75, 1.25]    25% of the products replaced, the others x U[0.75, 1.25]
  medium      every quantity = nominal x U[0.50, 1.50]    50% of the products replaced, the others x U[0.50, 1.50]
  high        every quantity drawn again in [1, 40]       all products replaced

Quantities vary around the nominal quantity, not around the previous one, so they do not drift.
"""
import numpy as np

from flp.problem.environment import FLPEnv
from flp.settings import INTENSITIES, QUANTITY, ROUTE_LENGTH, TRAINING_PERIODS


# ---------------------------------------------------------------------------------------------- products
def random_product(n, rng):
    length = int(rng.integers(ROUTE_LENGTH[0], min(ROUTE_LENGTH[1], n) + 1))
    route = [int(x) for x in rng.choice(n, size=length, replace=False)]
    quantity = int(rng.integers(QUANTITY[0], QUANTITY[1] + 1))
    return [route, quantity, quantity]


def random_mix(n, rng):
    return [random_product(n, rng) for _ in range(int(rng.integers(2, n + 1)))]


def demand_of(products, n):
    """Transportation demand of a product mix (N x N)."""
    demand = np.zeros((n, n))
    for route, _, quantity in products:
        for a, b in zip(route[:-1], route[1:]):
            demand[a, b] += quantity
    return demand


# ----------------------------------------------------------------------------------------------- changes
def _vary(product, rng, level):
    route, nominal, _ = product
    return [list(route), nominal, max(1, int(round(nominal * rng.uniform(1.0 - level, 1.0 + level))))]


def apply_change(products, n, rng, change, intensity):
    """The product mix after one change ('FM' or 'VM') of an intensity ('low', 'medium' or 'high')."""
    level = INTENSITIES[intensity]
    if change == 'FM':
        if level >= 1.0:
            return [[list(r), nominal, int(rng.integers(QUANTITY[0], QUANTITY[1] + 1))] for r, nominal, _ in products]
        return [_vary(p, rng, level) for p in products]
    assert change == 'VM', change
    if level >= 1.0:
        return random_mix(n, rng)
    leaving = min(len(products), max(1, int(round(level * len(products)))))
    staying = sorted(rng.choice(len(products), size=len(products) - leaving, replace=False).tolist())
    kept = [_vary(products[i], rng, level) for i in staying]
    arriving = leaving + int(rng.integers(-1, 2))                    # as many as those leaving, plus or minus one
    arriving = int(np.clip(arriving, max(1, 2 - len(kept)), max(1, n - len(kept))))
    return kept + [random_product(n, rng) for _ in range(arriving)]


# ------------------------------------------------------------------------------------ training environment
class DemandChangeEnv(FLPEnv):
    """
    Training: `reset()` moves to the next period. A sequence has `periods` periods. The first one starts from the
    default layout with a new random product mix; at each later one the demand changes, and the episode starts from
    the best layout of the previous period.
    Test: `reset(demand, demand_id, start)` works as in FLPEnv.
    """

    def __init__(self, n, change='VM', periods=TRAINING_PERIODS, **options):
        self.change, self.periods = change, periods
        self.products, self.period, self.intensity = None, 0, None
        super().__init__(n, **options)

    def reset(self, demand=None, demand_id=None, start=None):
        if demand is not None:
            return super().reset(demand, demand_id, start)
        if self.products is None or self.period >= self.periods - 1:
            self.products, self.period, self.intensity, start = random_mix(self.n, self.rng), 0, None, None
        else:
            start = self.best_layout
            self.intensity = tuple(INTENSITIES)[int(self.rng.integers(len(INTENSITIES)))]
            self.products = apply_change(self.products, self.n, self.rng, self.change, self.intensity)
            self.period += 1
        return super().reset(demand_of(self.products, self.n), None, start)
