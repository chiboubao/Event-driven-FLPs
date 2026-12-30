"""
Every setting of the paper in one place, and the folders of the repository.

FM and VM are the two kinds of demand change:
  FM  quantity changes: the products and their routings stay the same, the quantities change;
  VM  product mix changes: some products leave, new ones arrive, and the quantities change too.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'                         # demand scenarios
MODELS = ROOT / 'models'                     # trained PPO policies and tuned temperatures of simulated annealing
RESULTS = ROOT / 'results'                   # raw results, tables and figures of the paper
RUNS = ROOT / 'runs'                         # where the scripts write by default (ignored by git)

# ---------------------------------------------------------------- the problem
SIZES = (4, 9, 16)                           # workstations
CHANGES = ('FM', 'VM')
INTENSITIES = {'low': 0.25, 'medium': 0.5, 'high': 1.0}
QUANTITY = (1, 40)                           # quantity of a product, drawn uniformly
ROUTE_LENGTH = (2, 4)                        # workstations visited by a product
PERIODS = 5                                  # periods of a scenario: 1 first demand, then 4 changes

# ---------------------------------------------------------------- PPO
SEEDS = tuple(range(5))                      # trained models per case
POLICY = 'VM'                                # the policy of the paper: trained on product mix changes, used for both kinds
TRAINING_STEPS = {4: 1_200_000, 9: 2_000_000, 16: 3_000_000}
TRAINING_PERIODS = 4                         # periods of a training sequence
CLIP = 0.1                                   # clipping ratio, chosen by experiments/train/calibrate_ppo.py
PPO = dict(n_envs=64, n_steps=128, epochs=4, n_minibatches=16, lr=3e-4, gamma=0.99, gae_lambda=0.95,
           entropy_coef=0.01, value_coef=0.5, max_grad_norm=0.5)
NETWORK = dict(d_model=64, n_layers=3, n_heads=4)
CALIBRATION = dict(clips=(0.1, 0.2, 0.3), seeds=(0, 1, 2), steps=1_500_000, workstations=9, change='VM')
EPISODES = (1, 16, 64)                       # K: the best layout of K episodes is kept

# ---------------------------------------------------------------- simulated annealing
T_STARTS = (0.01, 0.02, 0.05, 0.2, 0.5, 1.0)     # temperatures relative to the cost of the default layout
T_ENDS = (0.002, 0.005, 0.01, 0.02)              # pairs with an end above the start are skipped: 23 pairs
TUNING = dict(scenarios_per_intensity=6, runs=2, episodes=16, seed=52000)

# ---------------------------------------------------------------- MILP
TIME_LIMIT = 900                             # seconds per demand

# ---------------------------------------------------------------- measuring conditions
JOBS = 4                                     # jobs at a time, the same for every method
TRAINING_THREADS = 2                         # threads of a training; everything else uses 1 thread


def episode_length(n):
    """Actions allowed per redesign."""
    return 40 if n == 4 else 8 * n


def case_name(change, n, seed=None):
    """'VM_M9' or 'VM_M9_seed0': the name of a case in every folder (M9 = 9 workstations)."""
    return f'{change}_M{n}' + ('' if seed is None else f'_seed{seed}')
