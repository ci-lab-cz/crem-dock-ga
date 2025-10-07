import logging
from itertools import islice

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcNumRotatableBonds
import signal

def sort_two_lists(primary, secondary, reverse=False):
    # sort two lists by order of elements of the primary list
    paired_sorted = sorted(zip(primary, secondary), key=lambda x: x[0], reverse=reverse)
    return map(list, zip(*paired_sorted))  # two lists


def take(n, iterable):
    return list(islice(iterable, n))


def calc_rtb(mol):
    # does not count things like amide or ester bonds
    return CalcNumRotatableBonds(Chem.RemoveHs(mol))


# class TimeoutException(Exception):
#     pass
def init_worker():
    signal.signal(signal.SIGALRM, _timeout_handler)

def _timeout_handler(signum, frame):
    # raise TimeoutException()
    raise TimeoutError()

def run_with_timeout(func, args=(), kwargs=None, timeout=5):
    if kwargs is None:
        kwargs = {}
    # Register the signal handler
    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout)            # schedule alarm in X seconds
    res = None
    try:
        res = func(*args, **kwargs)
    finally:
        signal.alarm(0)              # cancel alarm
        signal.signal(signal.SIGALRM, old_handler)
        return res

import time
from functools import wraps

def timed(func, message=''):
    @wraps(func)
    def wrapper(*args, **kwargs):
        s = time.time()
        out = func(*args, **kwargs)
        logging.debug(f"{func.__name__} {message} took {time.time() - s:.6f} s")
        return out
    return wrapper
