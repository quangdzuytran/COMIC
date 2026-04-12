import contextlib
import oyaml as yaml
import time

from typing import Dict, NamedTuple


def range_constructor(loader: yaml.SafeLoader, node: yaml.nodes.ScalarNode):
    vals = loader.construct_scalar(node).replace(' ', '').split('..')
    start = 0
    end = int(vals[-1])
    if len(vals) == 2:
        start = int(vals[0])
    return list(range(start, end + 1))


def get_loader():
    loader = yaml.SafeLoader
    loader.add_constructor("!range", range_constructor)
    return loader


def read_config(path):
    with open(path, 'r') as f:
        params: Dict = yaml.load(f, Loader=get_loader()) or {}
    return params


@contextlib.contextmanager
def Timer(name=None, verbose=None):
    verbose = verbose is not None or name is not None
    if verbose:
        print(f'Starting {name}...')
    start = time.perf_counter()
    timer = NamedTuple('timer', elapsed=str)
    yield timer
    timer.elapsed = float(time.perf_counter() - start)
    if verbose:
        print(f'Finished {name} in {timer.elapsed:.3f}s\n')