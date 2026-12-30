"""
Jobs side by side, each in a fresh process, under the measuring conditions of the paper: the same number of jobs at a
time for every method, one thread per job (two for a training), and only the fast cores of the processor.
"""
import argparse
import ctypes
import multiprocessing
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from flp.settings import CHANGES, JOBS, MODELS, RUNS, SEEDS, SIZES


def options(description, *, seeds=False, models=False, jobs=JOBS):
    """The options shared by the scripts of experiments/. Without any option, a script does the whole experiment of the paper."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workstations', type=int, nargs='+', default=list(SIZES), choices=SIZES)
    parser.add_argument('--changes', nargs='+', default=list(CHANGES), choices=CHANGES, help='FM: quantities; VM: product mix')
    if seeds:
        parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS), help='trained models')
    if models:
        parser.add_argument('--models', type=Path, default=MODELS, help='folder of the models (default: those of the paper)')
    parser.add_argument('--out', type=Path, default=RUNS, help='output folder; finished work in it is skipped (default: runs/)')
    parser.add_argument('--jobs', type=int, default=jobs, help='jobs at a time')
    return parser


def _fast_cores():
    """Windows, processors with fast and slow cores: the numbers of the fast ones."""
    kernel = ctypes.WinDLL('kernel32')
    size = ctypes.c_ulong(0)
    kernel.GetSystemCpuSetInformation(None, 0, ctypes.byref(size), None, 0)
    buffer = ctypes.create_string_buffer(size.value)
    if not kernel.GetSystemCpuSetInformation(buffer, size, ctypes.byref(size), None, 0):
        return []
    efficiency, offset = {}, 0
    while offset < size.value:
        length, _, _, _, core, _, _, _, level = struct.unpack_from('<IIIHBBBBB', buffer, offset)
        efficiency[core] = level
        offset += length
    return [c for c, level in efficiency.items() if level == max(efficiency.values())]


def use_fast_cores():
    """On Windows, keep this process on the fast cores and at full speed. No effect on other systems."""
    if sys.platform != 'win32':
        return
    kernel = ctypes.WinDLL('kernel32')
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kernel.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    cores = _fast_cores()
    if cores:
        kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), sum(1 << c for c in cores))
    not_slowed_down = struct.pack('<III', 1, 1, 0)
    kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, not_slowed_down, len(not_slowed_down))


def _keep_awake(on):
    if sys.platform == 'win32':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def run_jobs(function, cases, jobs=JOBS, label=lambda case: ' '.join(map(str, case))):
    """
    function(*case) for every case, `jobs` at a time. Gives (case, result) as soon as a job ends.
    label: function (case) -> text printed when it ends.
    """
    cases = list(cases)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'                             # read by the new processes when they start
    begin = time.time()
    _keep_awake(True)
    try:
        with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context('spawn'), initializer=use_fast_cores,
                                 max_tasks_per_child=1) as pool:
            running = {pool.submit(function, *case): case for case in cases}
            for count, job in enumerate(as_completed(running), 1):
                case, result = running[job], job.result()
                print(f'[{count}/{len(cases)}] {label(case)}   ({(time.time() - begin) / 60:.1f} min since the start)', flush=True)
                yield case, result
    finally:
        _keep_awake(False)
