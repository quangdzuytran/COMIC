import ast
import hashlib
import importlib
import inspect
import json
import logging
import sys
sys.path.append('')

from collections import OrderedDict
from copy import deepcopy
from functools import partial
from glob import glob
from itertools import product
from typing import List

from src.globals import *
from src.utils.misc import read_config


def load_function(function, module=None, file=None):
    if module is None:
        module = '.'.join(file.split('/'))[:-3]
    mod = importlib.import_module(module)
    return getattr(mod, function)


def load_methods(names):
    module_paths = list(glob('src/methods/*.py'))
    module_names = [path[:-3].replace('/', '.') for path in module_paths]
    modules = {}
    funcs = {}
    remaining = []
    for name in names:
        expected_module = f'src.methods.{name}'
        if expected_module in module_names:
            modules[expected_module] = importlib.import_module(expected_module)
            funcs[name] = (getattr(modules[expected_module], name), modules[expected_module])
            modules.pop(expected_module)
            logging.info(f'Function {name} found in module {expected_module}')
        else:
            remaining.append(name)
    
    for name in remaining:
        for module_name in module_names:
            modules[module_name] = modules.get(module_name, importlib.import_module(module_name))
            module = modules[module_name]
            if hasattr(module, name):
                funcs[name] = (getattr(module, name), module)
                logging.info(f'Function {name} found in module {module_name}')
                break

        if name not in funcs:
            raise ValueError(f'Method {name} not found.')

    return [funcs[name] for name in names]


def search_all_sources(file):
    def visit_ImportFrom(node):
        if node.module is not None and node.level == 0:
            mod = importlib.import_module(node.module)
            if hasattr(mod, '__file__') and mod.__file__.startswith(str(PROJECT_ROOT)):
                path = str(Path(mod.__file__).relative_to(PROJECT_ROOT))
                if path not in q:
                    q.append(path)

    node_iter = ast.NodeVisitor()
    node_iter.visit_ImportFrom = visit_ImportFrom

    q = [str(Path(file).absolute().relative_to(PROJECT_ROOT))]
    sources = OrderedDict()
    visited = set()
    for u in q:
        visited.add(u)
        with open(u) as f:
            content = f.read()
            sources[u] = content
            node_iter.visit(ast.parse(content))
    
    return sources


IGNORED_PARAMS_LIST = (
    'bnn_prune',
    'conditional_model',
    'gmm_max_iters',
    'gmm_n_components',
    'marginal_model',
    'num_mc_samples',
    'num_random_restarts',
    'sample_bnn_posterior',
    'seed',
    'verbose',
)


def hash_function(source, function, params):
    _params = deepcopy(params)
    for k in IGNORED_PARAMS_LIST:
        _params.pop(k, None)
    for v in _params.values():
        if isinstance(v, dict):
            for k in IGNORED_PARAMS_LIST:
                v.pop(k, None)
    _sources = search_all_sources(source)
    _source = '\r\n'.join((key + '\n' + value for key, value in _sources.items()))
    _params = json.dumps(flatten_dict(_params, ''), separators=(',', ':'), sort_keys=True)
    hash_value = hashlib.sha512((f'{_source}\r\n{function}\r\n{_params}').encode()).hexdigest()
    return hash_value


def bind_methods(methods, method_cfg):
    funcs: List[Method] = []
    for method, module in methods:
        method_file = inspect.getfile(module)
        try:
            grid = method_cfg.get(method.__name__, {}).copy()
            params_grid = eval_params_grid(grid)
        except:
            params_grid = [{}]
        def func(params):
            method_hash = hash_function(source=method_file, function=method.__name__, params=params)
            return Method(name=method.__name__, func=partial(method, **params), params=params, hash=method_hash)
        funcs.extend(map(func, params_grid))

    return funcs


def prepare_experiment(args):
    cfg = read_config(CONF_FILE.format(exp_type=args.exp_type, cfg_name=args.cfg))
    methods = load_methods(args.methods)
    methods = bind_methods(methods, cfg.get('methods', {}))
    
    return methods, cfg


def eval_params_grid(grid):
    flatten_grid = flatten_dict(grid, 'root')

    for key, value in flatten_grid.items():
        if not isinstance(value, list):
            flatten_grid[key] = [value]
    
    keys = list(flatten_grid.keys())
    values = list(flatten_grid.values())

    grid = [unflatten_dict(dict(zip(keys, params)))['root'] for params in product(*values)]
    return grid


def generate_datasets(data_cfg) -> List[Datapoint]:
    data_cfg = data_cfg.copy()
    generator = load_function(function=data_cfg['generator'], file=GEN_FILE)
    grid = data_cfg['grid']
    params_grid = eval_params_grid(grid)

    def func(params):
        params_dict = inspect.getcallargs(generator, **params)
        samples = generator(**params_dict)
        return Datapoint(samples=samples, params=params_dict)

    datasets = list(map(func, params_grid))
    logging.info(f'Generated {len(datasets)} datasets')

    return datasets


def flatten_dict(tree, root_name=''):
    q = [(root_name, tree)]
    res = {}
    for name, node in q:
        if not isinstance(node, dict):
            res[name] = node
        else:
            for child_name, child_node in sorted(node.items()):
                q.append((name + LEVEL_SEP + child_name, child_node))
    return res


def unflatten_dict(d):
    res = {}
    for key, value in sorted(d.items()):
        root = res
        levels = key.split(LEVEL_SEP)
        for level in levels[:-1]:
            if level not in root:
                root[level] = dict()
            root = root[level]
        root[levels[-1]] = value
    return res