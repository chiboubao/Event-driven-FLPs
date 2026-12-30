# Facility layout redesign under unexpected demand changes

Code, data and results of the paper *Exact, heuristic and learning methods for facility layout redesign under unexpected demand
changes: a comparison at equal computing time* (Amine Chiboub, in preparation). Three families of methods are compared:

| Family | Method | Code |
|---|---|---|
| Learning | PPO with an attention network. One training per workshop size; the policy is then used on any demand, without training again. An episode never goes back to a layout already visited | [`flp/methods/ppo/`](flp/methods/ppo) |
| Heuristic | Simulated annealing, with the moves and the cost function of PPO | [`flp/methods/simulated_annealing.py`](flp/methods/simulated_annealing.py) |
| Exact | A mixed-integer linear program (MILP), solved by HiGHS or by Gurobi | [`flp/methods/milp/`](flp/methods/milp) |

**The problem.** A workshop has 4, 9 or 16 workstations, one per site. The transportation demand changes unexpectedly, and
the layout must be redesigned quickly: the site, the orientation and the shape of each workstation (its pickup point P and its
delivery point D). The cost is the loaded travel plus the optimal empty travel of the vehicles. There are two kinds of change:

- **FM**, quantity changes: the same products, other quantities;
- **VM**, product mix changes: products leave, others arrive with new routings, and the quantities change too.

The workshop is an [environment for reinforcement learning](#use-the-environment-in-your-own-work) that can also be used alone, with 4 to
49 workstations.

![Score against computing time](results/figures/score_against_time.png)

**Score after a demand change.** 0 = default layout, 100 = best layout of Gurobi after 15 minutes: 100 x (default cost - cost) /
(default cost - cost of Gurobi). Mean of 300 changes and 5 runs, for FM / VM. PPO and simulated annealing start from the layout in
place, and simulated annealing has exactly the time of PPO.

| Workstations | Time | PPO | Simulated annealing | MILP, Gurobi | MILP, HiGHS |
|---|---|---|---|---|---|
| 4 | 0.09 s | 96.8 / 97.6 | 99.8 / 99.7 | 100 / 100 | 95.4 / 94.3 |
| 9 | 0.27 s | 97.0 / 95.7 | 97.0 / 95.7 | 65.0 / 67.8 | 1.7 / 2.3 |
| 9 | 0.88 s | 98.3 / 97.2 | 98.4 / 97.7 | 65.0 / 67.8 | 1.7 / 2.3 |
| 16 | 1.3 s | 99.4 / 97.5 | 99.9 / 99.4 | 18.5 / 17.8 | 0.0 / 0.0 |
| 16 | 5.2 s | 100.7 / 99.3 | 101.7 / 101.6 | 36.4 / 34.6 | 2.0 / 2.3 |

These times are those of 16 or 64 episodes of PPO. The solvers are read at the next whole second, which favours them.

With 4 workstations, the exact method is the best choice, since Gurobi proves the optimum in 0.2 s on average. With 16, Gurobi needs a
median of one to three minutes to reach the cost that the two other methods reach in 1 to 5 s. Simulated annealing and PPO are equal
with 9 workstations, up to half a point. With 4 and 16 workstations, simulated annealing is ahead by 0.6 to 3.1 points. If PPO plays
only one episode, simulated annealing is ahead at every size, by 2.3 to 4.4 points.

PPO changes fewer workstations at each redesign with 9 and 16 workstations: with 16 episodes, 3.0 / 7.1 against 4.0 / 8.1, and
6.2 / 13.1 against 8.6 / 15.5. With 4 workstations, the two methods change the same number.

![Score against workstations changed](results/figures/score_against_changes.png)

Larger marks for PPO and simulated annealing (SA) mean more time: K = 1, 16 and 64 episodes of PPO. The solvers do not see the layout in
place. All the tables are in [`results/tables/`](results/tables).

## Installation

With Python 3.11, the version used for the paper:

```
git clone https://github.com/chiboubao/Event-driven-FLPs.git
cd Event-driven-FLPs
pip install -r requirements.txt
```

For the MILP with Gurobi, also `pip install gurobipy` and a licence (free for academics). Everything else works without it.

All the commands below are run from this folder. In PyCharm or VS Code, open this folder itself as the project.

## Check that everything works

```
python quick_check.py
```

This runs a short version of every script, and compares its results with those of the paper wherever they can be compared: costs and layouts
of PPO, optima of the solvers, tables and figures made again from the raw results. It takes about 4 minutes on the computer of the paper,
and prints one line per check. `DIFFERENT` means that a script works but that some of its results are not exactly those of the paper;
another processor or other versions of the packages can be the reason. Then:

```
python example.py          the three methods on one demand change, with a picture (1 minute)
python episode.py          the environment at work: random moves, as an animated picture (10 seconds)
python -m unit_tests       the checks of the code alone (1 minute)
```

## Structure

```
flp/                          the library
  settings.py                 every setting of the paper in one place
  problem/                    environment.py (layouts, actions, cost, display), geometry.py, empty_travel.py,
                              demand_changes.py (FM and VM changes), scenarios.py (test files), workshops/
  methods/
    ppo/                      network.py, training.py, policy.py (use of a trained policy)
    simulated_annealing.py
    milp/                     model.py (the formulation), solvers.py (HiGHS and Gurobi), progress.py (cost over time)
    enumeration.py            optimum with 4 workstations by listing every layout, to check the MILP
  runner.py, results.py, plotting.py
experiments/
  train/                      before the tests: train_ppo.py, calibrate_ppo.py, validate_ppo.py, tune_sa.py
  test/                       the methods on the test scenarios: test_ppo_and_sa.py, test_milp.py, test_ppo_policies.py,
                              test_enumeration.py. Two shorter tests explain the results: test_search.py (which layouts PPO and
                              simulated annealing try) and test_sa_layouts.py (simulated annealing with a number of layouts
                              instead of a time)
  analyse/                    the tables and the two figures of results (score_against_*.py), from the raw results
  figures/                    the other figures, plotted from the environment, the policies and their training logs
data/                         demand scenarios: test and validation
models/                       30 trained PPO policies, and the tuned temperatures of simulated annealing. The method uses the 15
                              policies trained on VM changes; the 15 others, trained on FM changes, serve for a comparison
results/                      raw/ (every redesign), tables/, figures/
unit_tests/                   checks of the code
quick_check.py, example.py, episode.py          the three commands above
```

## Run the experiments again

Without any option, a command does the whole experiment of the paper. The options `--workstations`, `--changes` and `--seeds`
choose a part of it, and `--help` lists the others. New files go to `runs/`, never into `models/` or `results/`. Finished work is
skipped, so the same command continues after an interruption.

| Step | Command | Time |
|---|---|---|
| **Train** | | |
| Clipping ratio of PPO | `python -m experiments.train.calibrate_ppo` | 1 hour |
| PPO policies | `python -m experiments.train.train_ppo` | 6.5 hours |
| Rule of no return, and one policy for both kinds of change | `python -m experiments.train.validate_ppo` | 20 minutes |
| Temperatures of simulated annealing | `python -m experiments.train.tune_sa` | 3 hours |
| **Test** | | |
| PPO and simulated annealing at equal time | `python -m experiments.test.test_ppo_and_sa` | 9 hours |
| MILP with HiGHS | `python -m experiments.test.test_milp --solver highs` | 2.6 days |
| MILP with Gurobi | `python -m experiments.test.test_milp --solver gurobi` | 1.8 days |
| Optimum with 4 workstations, every layout being listed | `python -m experiments.test.test_enumeration` | 30 seconds |
| Each PPO policy on both kinds of change | `python -m experiments.test.test_ppo_policies` | 30 minutes |
| The same, when PPO may go back to a visited layout | `python -m experiments.test.test_ppo_policies --without-rule` | 30 minutes |
| Layouts tried by PPO and simulated annealing, on a sample | `python -m experiments.test.test_search` | 3 minutes |
| Simulated annealing with a number of layouts instead of a time | `python -m experiments.test.test_sa_layouts` | 6 minutes |
| **Analyse** | | |
| Every table, and the two figures of results | `python -m experiments.analyse.all` | 2 minutes |
| The other figures | `python -m experiments.figures.redesign`, `.configurations`, `.training`, `.decision` | 15 seconds at most |

`validate_ppo`, `tune_sa` and the tests use the models of the paper; add `--models runs/models` to use your own. `test_search` also reads the
results of `test_ppo_and_sa` (`--results runs/results` for your own). To analyse new and complete runs:
`python -m experiments.analyse.all --results runs/results --models runs/models`.

Short versions, about 1 minute each:

```
python -m experiments.train.train_ppo --workstations 4 --changes FM --seeds 0 --steps 20000
python -m experiments.test.test_ppo_and_sa --workstations 9 --changes VM --seeds 0 --scenarios 1
python -m experiments.test.test_milp --solver highs --workstations 4 --scenarios 1
```

**What is reproducible.** The scenarios are made again identically from their seeds (`python -m experiments.make_scenarios`). The
stored policies give exactly the costs of the paper. A new training with the same seed can give a slightly different policy on
another processor. Simulated annealing and the solvers stop after a time, so their results depend on the speed of the computer.

**Measuring conditions of the paper.** One computer (Intel Core Ultra 7 255HX, 32 GB, Windows 11), mains power, fast cores of the
processor only, 4 jobs at a time for every method; 2 threads per training, 1 thread for everything else. The scripts do this by
themselves on Windows. The code has not been tested on Linux or macOS; there, the choice of the cores is left to the system.

## From the paper to the files

| In the paper | Made by | Result |
|---|---|---|
| Figure 1, one redesign | `experiments.figures.redesign` | `results/figures/redesign` |
| Figure 2, the 20 configurations | `experiments.figures.configurations` | `results/figures/configurations` |
| Table 2, the demand changes | | `flp/settings.py`, `flp/problem/demand_changes.py` |
| Table 3, sizes | `experiments.analyse.sizes` | [`sizes`](results/tables/sizes.txt) |
| Section 3.5, optima by listing every layout | `experiments.test.test_enumeration` | last line of 4 workstations in [`solvers`](results/tables/solvers.txt) |
| Section 4.2, temperatures of simulated annealing | `experiments.train.tune_sa` | `models/simulated_annealing/`, [`temperatures`](results/tables/temperatures.txt) |
| Tables 4 and 5, network and training of PPO | | `flp/methods/ppo/network.py`, `flp/settings.py` |
| Figure 3, training | `experiments.figures.training` | `results/figures/training` |
| Section 4.3, clipping ratio | `experiments.train.calibrate_ppo` | `results/raw/ppo_calibration.json` |
| Section 4.3, rule of no return, one policy for both kinds of change | `experiments.train.validate_ppo` | [`validation`](results/tables/validation.txt) |
| Section 5.1, test demands met during the trainings | `experiments.analyse.training_demands` | [`training_demands`](results/tables/training_demands.txt) |
| Table 6, the two solvers | `experiments.test.test_milp` | [`solvers`](results/tables/solvers.txt) |
| Table 7, distance to the optimum | `experiments.test.test_ppo_and_sa` | [`optimum`](results/tables/optimum.txt) |
| Table 8 and Figure 4, equal time | `experiments.test.test_ppo_and_sa` | [`equal_time`](results/tables/equal_time.txt), `results/figures/score_against_time` |
| Section 6.2, time that a solver needs to equal the two others | `experiments.analyse.reaction_time` | [`reaction_time`](results/tables/reaction_time.txt) |
| Table 9, the policies, and training time | `experiments.test.test_ppo_policies` | [`policies`](results/tables/policies.txt), [`computing_times`](results/tables/computing_times.txt) |
| Table 10 and Figure 5, workstations changed | `experiments.test.test_ppo_and_sa` | [`moving_cost`](results/tables/moving_cost.txt), `results/figures/score_against_changes` |
| Section 7.2, layouts tried | `experiments.test.test_search`, `experiments.test.test_sa_layouts` | [`search`](results/tables/search.txt) |
| Section 7.3, demands of two earlier papers | `experiments.analyse.earlier_demands` | [`earlier_demands`](results/tables/earlier_demands.txt) |

## Data and results

- **A layout** is a list of integers, one per workstation: 20 x site + 5 x reference corner + shape. Sites, corners and shapes are
  numbered from 0. `FLPEnv.describe(layout)` writes it in words.
- **A demand** is a matrix: `demand[i][j]` = loaded trips from workstation i to workstation j.
- **Names.** `VM_M9_seed0`: product mix changes, 9 workstations, trained model 0. `M9_VM_low_01|2`: a scenario and its period,
  numbered from 0. In the csv files, the column `period` starts from 1. Period 1 is the first demand; the results of the paper are
  over the demand changes, periods 2 to 5.

| File in `results/raw/` | Content |
|---|---|
| `ppo_and_sa/<case>_seed<s>.csv` | One line per redesign: method, `start` (`current` = layout in place, `default` = default layout), `episodes` (K of PPO; for simulated annealing, the K whose time it gets), seconds, cost, cost of the default layout, workstations changed, iterations of simulated annealing, layout |
| `ppo_policies/policy_<A>_on_<case>_seed<s>.csv` | The policy trained on A, best of 16 episodes |
| `ppo_policies_without_rule/` | The same files, when an episode may go back to a layout already visited |
| `ppo_validation/<case>_seed<s>.csv` | PPO on the validation scenarios, with and without the rule of no return |
| `ppo_calibration.json` | Validation scores of the three clipping ratios |
| `search/<case>_seed<s>.csv` | On a sample of the changes: number of layouts tried by PPO and by simulated annealing, number of different ones, time that PPO spends in its network and in the estimated savings |
| `sa_layouts/<case>_x<times>.csv` | Simulated annealing with 1 or 24 times as many layouts as 16 episodes of PPO |
| `milp_<solver>/solutions_<case>.json` | For each period: cost, proven lower bound, status (`optimal`, or `limit` after 15 minutes), seconds, layout |
| `milp_<solver>/progress_M<N>.csv` | Every improvement of the best cost during the search. Periods with the same demand are solved once and appear once |
| `enumeration_M4.csv` | Optimum of each demand with 4 workstations, every layout being listed |

## Use the environment in your own work

![Twenty random moves with 9 workstations](docs/episode.gif)

This picture is the display of the environment: green for the corner of a site, blue for the reference corner of a workstation, which gives its
orientation, red for a pickup or delivery point, and purple for two points at the same place. The numbers are distances. It was made by
`python episode.py`.

```python
import numpy as np
from flp.problem.environment import FLPEnv

env = FLPEnv(9)                                    # 4, 9, 16, 25, 36 or 49 workstations
demand = np.zeros((9, 9))
demand[0, 4] = demand[4, 7] = 12                   # 12 trips from W1 to W5, then from W5 to W8
observation = env.reset(demand)                    # starts from the default layout
observation, reward, done = env.step(2)            # env.action_names[2] is 'W1: L_shape'
print('cost:', env.cost)
print(env.describe(env.layout))
env.render('layout.png')
```

- **Actions.** For each workstation, 5 shapes and 2 rotations; then the exchange of the sites of two workstations. This gives 34 actions
  with 4 workstations, 99 with 9 and 1,519 with 49.
- **Reward.** The cost saved by the move, in share of the cost of the default layout. The rewards of an episode add up to the share removed.
- **Options.** `canonical=True` replaces every layout by one of its 8 symmetric images, always the same. `allow_overlap=False` forbids two
  points at the same place. `lookahead=False` leaves the estimated saving of each action out of the observation: with 49 workstations, a
  move then takes less than 1 ms instead of about 50.
- **Demand changes.** `DemandChangeEnv` in `flp/problem/demand_changes.py` gives a new random demand at each episode. It is the environment of
  the trainings.

This is the latest version of [FLP-Env-RL](https://github.com/chiboubao/FLP-Env-RL). Its layouts, moves and costs are the same: 15,260 random
moves were played in both environments, at the six sizes, without any difference. Distances are read in tables, so a move takes less than
0.5 ms up to 16 workstations, and TensorFlow, NetworkX and PuLP are no longer needed. The observation and the reward are different.

## Licence and citation

Apache 2.0, see [LICENSE](LICENSE). To cite this work, use the button *Cite this repository* on GitHub, or [CITATION.cff](CITATION.cff).
