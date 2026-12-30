"""Run every check:  python -m unit_tests     (about 1 minute; pytest also works)"""
import time

from unit_tests import test_methods, test_problem

for module in (test_problem, test_methods):
    for name, test in list(vars(module).items()):
        if name.startswith('test_') and callable(test):
            begin = time.time()
            test()
            print(f'ok   {name}   ({time.time() - begin:.1f} s)', flush=True)
print('all the checks passed')
