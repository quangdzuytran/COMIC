import sys
sys.path.append('')

import numpy as np
import os
import warnings
with warnings.catch_warnings():
    warnings.simplefilter('ignore', category=DeprecationWarning)
    import pandas as pd

from importlib import import_module
from typing import List

from src.globals import *


TUEBINGEN_DISCRETE_PAIRS = [47, 70, 107]
TUEBINGEN_MULTIVARIATE_PAIRS = [52, 53, 54, 55, 71, 105]


def load_error(**kwargs):
    raise Exception("Dataset not found!")


def load_ANLSMN_pairs(data_path: str, model: str, pair_id: int):
    assert model in ['AN', 'AN-s', 'LS', 'LS-s', 'MN-U']
    assert (pair_id >= 1) & (pair_id <= 100)
    pair_meta_path = os.path.join(data_path, model, 'pairs_gt.txt')
    pair_data_path = os.path.join(data_path, model, f'pair_{pair_id}.txt')
    
    ground_truth = np.loadtxt(pair_meta_path)[pair_id - 1]
    pair_data = pd.read_csv(pair_data_path, header=0, delimiter=',')

    if ground_truth == 1:  # true order
        cause, effect = pair_data.iloc[:, 1:2].values, pair_data.iloc[:, 2:3].values
    elif ground_truth == 0:  # wrong order
        cause, effect = pair_data.iloc[:, 2:3].values, pair_data.iloc[:, 1:2].values
    else:
        raise ValueError('Invalid ground truth:', ground_truth)

    return Datasamples(
        cause=cause,
        effect=effect,
        info=Datainfo(
            model=model,
            pair_id=pair_id,
        )
    )


def load_Benchmark_generic(data_path: str, model: str, pair_id: int, discrete: bool = False, multivariate: bool = False):
    pair_meta_path = os.path.join(data_path, model, 'pairmeta.txt')
    pair_data_path = os.path.join(data_path, model, f'pair{pair_id:04d}.txt')
    
    meta_data = pd.read_table(
        pair_meta_path,
        header=None,
        sep='\s+',
        index_col=0,
        names=['id', 'cause_start', 'cause_end', 'effect_start', 'effect_end', 'weight']
    )
    pair_data = pd.read_csv(pair_data_path, sep='\s+', header=None)

    cause = pair_data.iloc[:, meta_data.loc[pair_id, 'cause_start'] - 1:meta_data.loc[pair_id, 'cause_end']].values
    effect = pair_data.iloc[:, meta_data.loc[pair_id, 'effect_start'] - 1:meta_data.loc[pair_id, 'effect_end']].values

    return Datasamples(
        cause=cause,
        effect=effect,
        info=Datainfo(
            model=model,
            pair_id=pair_id,
            weight=meta_data.loc[pair_id, 'weight'],
            discrete=discrete,
            multivariate=multivariate,
        )
    )


def load_Benchmark_simulated(data_path: str, model: str, pair_id: int):
    assert model in ['SIM', 'SIM-c', 'SIM-G', 'SIM-ln']
    assert (pair_id >= 1) & (pair_id <= 100)
    return load_Benchmark_generic(data_path=data_path, model=model, pair_id=pair_id)


def load_Tuebingen(data_path: str, pair_id: int):
    assert (pair_id >= 1) & (pair_id <= 108)
    discrete = pair_id in TUEBINGEN_DISCRETE_PAIRS
    multivariate = pair_id in TUEBINGEN_MULTIVARIATE_PAIRS
    return load_Benchmark_generic(data_path=data_path, model='', pair_id=pair_id, discrete=discrete, multivariate=multivariate)


def load_Dataverse_pairs(data_path: str, model: str, pair_id: int):
    def str_to_numpy(data_string: str):
        return np.array([float(e) for e in data_string.strip().split(' ')], dtype=np.float32).reshape(-1, 1)
    
    assert model in ['CE-Cha', 'CE-Multi', 'CE-Net']
    assert (pair_id >= 1) & (pair_id <= 300)
    pair_meta_path = os.path.join(data_path, f'{model}_targets.csv')
    pair_data_path = os.path.join(data_path, f'{model}_pairs.csv')

    ground_truths = pd.read_csv(pair_meta_path)
    pairs = pd.read_csv(pair_data_path)
    ground_truth = ground_truths.loc[pair_id - 1, 'Target']
    if ground_truth == 1:
        cause = str_to_numpy(pairs.loc[pair_id - 1, 'A'])
        effect = str_to_numpy(pairs.loc[pair_id - 1, 'B'])
    elif ground_truth == -1:
        cause = str_to_numpy(pairs.loc[pair_id - 1, 'B'])
        effect = str_to_numpy(pairs.loc[pair_id - 1, 'A'])
    else:
        raise ValueError('Invalid ground truth:', ground_truth)
    return Datasamples(
        cause=cause,
        effect=effect,
        info=Datainfo(
            model=model,
            pair_id=pair_id,
        )
    )


def load_dataset(dataset: str, **kwargs) -> Datasamples:
    data_path = os.path.join('data', dataset)
    loader = getattr(import_module(__name__), f'load_{dataset}', load_error)
    data = loader(data_path, **kwargs['kwargs'])
    return data


def load_ground_truths_ANLSMN_pairs(data_path: str, model: str, pair_ids: List[int]):
    assert model in ['AN', 'AN-s', 'LS', 'LS-s', 'MN-U']
    pair_meta_path = os.path.join(data_path, model, 'pairs_gt.txt')
    ground_truths = np.loadtxt(pair_meta_path)[np.array(pair_ids) - 1]
    return ground_truths


def load_ground_truths_Benchmark_simulated(data_path: str, model: str, pair_ids: List[int]):
    assert model in ['SIM', 'SIM-c', 'SIM-G', 'SIM-ln']
    pair_meta_path = os.path.join(data_path, model, 'pairmeta.txt')
    meta_data = pd.read_table(
        pair_meta_path,
        header=None,
        sep='\s+',
        index_col=0,
        names=['id', 'cause_start', 'cause_end', 'effect_start', 'effect_end', 'weight']
    ).loc[pair_ids, :]
    ground_truths = np.array(meta_data['cause_end'] < meta_data['effect_end'])
    return ground_truths


def load_ground_truths_Tuebingen(data_path: str, pair_ids: List[int]):
    pair_meta_path = os.path.join(data_path, 'pairmeta.txt')
    meta_data = pd.read_table(
        pair_meta_path,
        header=None,
        sep='\s+',
        index_col=0,
        names=['id', 'cause_start', 'cause_end', 'effect_start', 'effect_end', 'weight']
    ).loc[pair_ids, :]
    ground_truths = np.array(meta_data['cause_end'] < meta_data['effect_end'])
    return ground_truths


def load_ground_truths_Dataverse_pairs(data_path: str, model: str, pair_ids: List[int]):
    assert model in ['CE-Cha', 'CE-Multi', 'CE-Net']
    pair_meta_path = os.path.join(data_path, f'{model}_targets.csv')
    data_df = pd.read_csv(pair_meta_path, index_col=0).loc[[f'pair{pair_id}' for pair_id in pair_ids], :]
    ground_truths = np.array(data_df['Target'] == 1.0)
    return ground_truths


def load_ground_truths_(dataset: str, **kwargs) -> np.ndarray:
    data_path = os.path.join('data', dataset)
    loader = getattr(import_module(__name__), f'load_ground_truths_{dataset}', load_error)
    ground_truths = loader(data_path, **kwargs['kwargs'])
    ground_truths = np.array(ground_truths).astype(np.bool_)
    return ground_truths


def load_ground_truths(dataset: str, pair_ids: List[int]):
    if dataset in ['AN', 'AN-s', 'LS', 'LS-s', 'MN-U']:
        return load_ground_truths_('ANLSMN_pairs', kwargs={'model': dataset, 'pair_ids': pair_ids})
    if dataset in ['SIM', 'SIM-c', 'SIM-G', 'SIM-ln']:
        return load_ground_truths_('Benchmark_simulated', kwargs={'model': dataset, 'pair_ids': pair_ids})
    if dataset == 'Tuebingen':
        return load_ground_truths_('Tuebingen', kwargs={'pair_ids': pair_ids})
    if dataset in ['CE-Cha', 'CE-Multi', 'CE-Net']:
        return load_ground_truths_('Dataverse_pairs', kwargs={'model': dataset, 'pair_ids': pair_ids})
