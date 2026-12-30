"""
The two solvers of the MILP: HiGHS (free, comes with scipy) and Gurobi (commercial, needs a licence).

Both receive the same Problem with the same settings: 1 thread, relative gap 1e-7, absolute gap 1e-6, integrality
tolerance 1e-6. Everything else has its default value.

A solver is a context manager. It starts before the clock of `solve_milp`, because Gurobi first asks a server for its
licence:   with highs(log_path) as run:   answer = run(problem, time_limit)
"""
import ctypes
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

RELATIVE_GAP = 1e-7
ABSOLUTE_GAP = 1e-6                          # the default of HiGHS
INTEGRALITY = 1e-6                           # the default of HiGHS


@dataclass
class Answer:
    values: np.ndarray                       # the variables of the best solution, or None
    objective: float
    bound: float                             # proven lower bound of the optimum, or None
    optimal: bool
    message: str


# ------------------------------------------------------------------------------------------------ HiGHS
def _flush():
    """HiGHS writes its log through the C library, not through Python."""
    sys.stdout.flush()
    for library in (('ucrtbase', 'msvcrt') if sys.platform == 'win32' else (None,)):
        try:
            ctypes.CDLL(library).fflush(None)
        except OSError:
            pass


@contextmanager
def _output_to(log_path):
    if log_path is None:
        yield
        return
    _flush()
    saved = os.dup(1)
    with open(log_path, 'w') as log:
        os.dup2(log.fileno(), 1)
        try:
            yield
        finally:
            _flush()
            os.dup2(saved, 1)
            os.close(saved)


@contextmanager
def highs(log_path=None):
    from scipy.optimize import Bounds, LinearConstraint, milp

    def run(problem, time_limit):
        options = {'disp': log_path is not None, 'mip_rel_gap': RELATIVE_GAP}
        if time_limit:
            options['time_limit'] = float(time_limit)
        r = milp(problem.cost, constraints=LinearConstraint(problem.matrix, problem.row_lower, problem.row_upper),
                 integrality=problem.integer.astype(float), bounds=Bounds(problem.lower, problem.upper), options=options)
        return Answer(r.x, r.fun, getattr(r, 'mip_dual_bound', None), r.status == 0, r.message)

    with _output_to(log_path):
        yield run


# ----------------------------------------------------------------------------------------------- Gurobi
PRIVATE_LINES = ('Academic license', 'Set parameter WLS', 'Set parameter LicenseID', 'Set parameter LogFile')


def _name_for_gurobi(path):
    """On Windows, Gurobi cannot open a file whose path has an accent. The path from the current folder usually has none."""
    path = str(path)
    if not path.isascii():
        try:
            path = os.path.relpath(path)
        except ValueError:                                 # on another drive
            pass
    return path


def _start_gurobi(log_path, patience):
    """A web licence comes from Gurobi's server: when it does not answer, try again for `patience` seconds."""
    import gurobipy as gp
    end = time.monotonic() + patience
    while True:
        env = gp.Env(empty=True)
        env.setParam('LogToConsole', 0)
        if log_path:
            env.setParam('LogFile', _name_for_gurobi(log_path))
        try:
            env.start()
            if log_path and not os.path.exists(log_path):
                raise RuntimeError(f'Gurobi cannot write its log in {log_path}: choose a folder without accents (option --out)')
            return env
        except gp.GurobiError:
            env.dispose()
            if time.monotonic() > end:
                raise
            time.sleep(30)


def _remove_private_lines(log_path):
    """Gurobi writes the licence number and the e-mail address of its holder in the log, which may be shared."""
    with open(log_path, encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
    with open(log_path, 'w', encoding='utf-8') as f:
        f.writelines(line for line in lines if not line.startswith(PRIVATE_LINES))


@contextmanager
def gurobi(log_path=None, patience=600):
    from gurobipy import GRB, Model

    def run(problem, time_limit):
        a, lo, hi, integer = problem.matrix, problem.row_lower, problem.row_upper, problem.integer
        equal, below, above = lo == hi, (lo != hi) & np.isfinite(hi), (lo != hi) & np.isfinite(lo)
        with Model(env=env) as m:
            m.Params.Threads = 1
            m.Params.MIPGap = RELATIVE_GAP
            m.Params.MIPGapAbs = ABSOLUTE_GAP
            m.Params.IntFeasTol = INTEGRALITY
            if time_limit:
                m.Params.TimeLimit = float(time_limit)
            v = m.addMVar(len(problem.cost), lb=problem.lower, ub=problem.upper, obj=problem.cost,
                          vtype=np.where(integer, GRB.INTEGER, GRB.CONTINUOUS))
            for rows, sense, side in ((equal, '=', hi), (below, '<', hi), (above, '>', lo)):
                if rows.any():
                    m.addMConstr(a[rows], v, sense, side[rows])
            m.optimize()
            if m.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT):
                raise RuntimeError(f'Gurobi stopped with status {m.Status}')
            optimal, bound = m.Status == GRB.OPTIMAL, float(m.ObjBound)
            answer = Answer(None, None, bound if np.isfinite(bound) else None, optimal, f'Gurobi status {m.Status}')
            if m.SolCount:
                answer.values, answer.objective = v.X, float(m.ObjVal)
                whole = np.round(answer.values[integer])
                # x may be 0.9999999, and at the time limit the empty travel of the best layout may not be the smallest yet:
                # fix this layout exactly and compute its flows again
                if not optimal or np.abs(answer.values[integer] - whole).max(initial=0) > 1e-9:
                    x = v[np.flatnonzero(integer)]
                    x.LB, x.UB = whole, whole
                    m.Params.LogFile = ''                  # the log keeps the search only
                    m.Params.TimeLimit = GRB.INFINITY
                    m.optimize()
                    if m.Status == GRB.OPTIMAL:
                        answer.values, answer.objective = v.X, float(m.ObjVal)
        return answer

    if log_path and os.path.exists(log_path):
        os.remove(log_path)                                # Gurobi adds to an existing file
    try:
        with _start_gurobi(log_path, patience) as env:
            yield run
    finally:
        if log_path and os.path.exists(log_path):
            _remove_private_lines(log_path)


SOLVERS = {'highs': highs, 'gurobi': gurobi}


# ------------------------------------------------------------------------------------------------ solve
def solve_milp(env, demand, solver='highs', time_limit=None, log_path=None, symmetry=True):
    """
    Returns a dictionary: cost, layout, bound, seconds (model building included) and status: 'optimal', 'limit' (best
    layout at the time limit) or 'failed' (no layout found). Every layout is checked with the cost of the environment.
    """
    from flp.methods.milp.model import build_model
    demand = np.asarray(demand, dtype=float)
    with SOLVERS[solver](log_path) as run:
        begin = time.perf_counter()
        problem = build_model(env, demand, symmetry)
        answer = run(problem, time_limit)
        seconds = time.perf_counter() - begin
    if answer.values is None:
        return dict(cost=None, layout=None, bound=answer.bound, status='failed', seconds=seconds, message=answer.message)
    layout = problem.layout(answer.values)
    env.set_demand(demand)
    cost = env.cost_of(layout)
    assert abs(cost - answer.objective) <= 1e-6 * max(1.0, cost), f'the model gives {answer.objective}, the environment {cost}'
    return dict(cost=cost, layout=layout, bound=cost if answer.optimal else answer.bound,
                status='optimal' if answer.optimal else 'limit', seconds=seconds, message=answer.message)
