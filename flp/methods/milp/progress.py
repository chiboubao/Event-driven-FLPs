"""The best cost over time, read in the log of a solver."""
import re

# a new best layout in a Gurobi log: 'Found heuristic solution: objective 918.0' or 'H  123  45   306.5  ...  12s'
FOUND = re.compile(r'^Found heuristic solution: objective ([\d.e+]+)')
NEW = re.compile(r'^[H*]\s*\d+\s+\d+\s+(?:\d+\s+)?([\d.e+]+)\s+([\d.e+]+|-)\s+\S+\s+\S+\s+(\d+)s\s*$')
# a line of the search in a HiGHS log: ... explored%  bound  best cost  gap ... seconds
LINE = re.compile(r'^\s*[A-Za-z]?\s+\d+\s+\d+\s+\d+\s+[\d.]+%\s+(\S+)\s+(\S+)\s+.*?([\d.]+)s\s*$')


def _gurobi(lines):
    second = 0                               # whole seconds; the first layouts have no time: 0
    for line in lines:
        if m := FOUND.match(line):
            yield second, float(m[1])
        elif m := NEW.match(line):
            second = int(m[3])
            yield second, float(m[1])
        elif line.startswith('Best objective'):
            return


def _highs(lines):
    for m in filter(None, map(LINE.match, lines)):
        if m[2] not in ('inf', '-inf'):
            yield float(m[3]), float(m[2])


def improvements(solver, log_path):
    """[(second, cost)]: each time the solver finds a cheaper layout."""
    out = []
    with open(log_path, encoding='utf-8', errors='replace') as f:
        for second, cost in (_gurobi if solver == 'gurobi' else _highs)(f):
            if not out or cost < out[-1][1]:
                out.append((second, cost))
    return out
