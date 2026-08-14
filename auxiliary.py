import logging
import multiprocessing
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


try:
    _FORK_CTX = multiprocessing.get_context("fork")
except ValueError:
    _FORK_CTX = multiprocessing.get_context()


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
    try:
        return func(*args, **kwargs)
    finally:
        signal.alarm(0)              # cancel alarm
        signal.signal(signal.SIGALRM, old_handler)


def _run_in_subprocess(func, args=(), kwargs=None, timeout=60, task_name='', mol_id=None):
    """Execute func in a child process; terminate on timeout."""
    if kwargs is None:
        kwargs = {}

    q = _FORK_CTX.Queue(1)
    current = multiprocessing.current_process()
    prev_daemonic = getattr(current, '_daemonic', False)
    prev_config_daemon = current._config.get('daemon', False)

    def target(queue, *t_args, **t_kwargs):
        try:
            res = func(*t_args, **t_kwargs)
            queue.put(('ok', res))
        except Exception as exc:
            queue.put(('error', exc))

    try:
        current._daemonic = False
        current._config['daemon'] = False
        p = _FORK_CTX.Process(target=target, args=(q, *args), kwargs=kwargs)
        p.start()
        p.join(timeout)
        if p.is_alive():
            logging.warning(f'Timeout in {task_name} for mol {mol_id}; terminating child process')
            p.terminate()
            p.join()
            return None
        if q.empty():
            logging.warning(f'No result returned in {task_name} for mol {mol_id}')
            return None
        status, payload = q.get_nowait()
        if status == 'error':
            logging.exception(f'Error in {task_name} for mol {mol_id}: {payload}')
            return None
        return payload
    except Exception:
        logging.exception(f'Failed to execute {task_name} in child process for mol {mol_id}')
        return None
    finally:
        current._daemonic = prev_daemonic
        current._config['daemon'] = prev_config_daemon
        try:
            q.close()
            q.cancel_join_thread()
        except Exception:
            pass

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
