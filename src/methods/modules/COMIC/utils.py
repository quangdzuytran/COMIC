import numpy as np
import torch

from collections import namedtuple
from typing import List, Optional


CausalScores = namedtuple('CausalScores', ['score_X', 'score_Y_X', 'score_Y', 'score_X_Y'])


def get_all_causal_scores(causal_scores: dict) -> list:
    all_scores_X = list()
    all_scores_Y_X = list()
    all_scores_Y = list()
    all_scores_X_Y = list()
    for i in causal_scores.keys():
        rr_causal_scores: CausalScores = causal_scores[i]
        all_scores_X.append(rr_causal_scores.score_X)
        all_scores_Y_X.append(rr_causal_scores.score_Y_X)
        all_scores_Y.append(rr_causal_scores.score_Y)
        all_scores_X_Y.append(rr_causal_scores.score_X_Y)
    return all_scores_X, all_scores_Y_X, all_scores_Y, all_scores_X_Y


def get_best_causal_scores(
        all_scores_X: list, 
        all_scores_Y_X: list, 
        all_scores_Y: list, 
        all_score_X_Y: list
    ) -> CausalScores:
    best_score_X = np.nanmin(all_scores_X)
    best_score_Y_X = np.nanmin(all_scores_Y_X)
    best_score_Y = np.nanmin(all_scores_Y)
    best_score_X_Y = np.nanmin(all_score_X_Y)
    return CausalScores(
        score_X=best_score_X,
        score_Y_X=best_score_Y_X,
        score_Y=best_score_Y,
        score_X_Y=best_score_X_Y,
    )


def set_seed(seed: Optional[int] = None):
    if seed is None:
        return
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def split_seed(seed: Optional[int], num_splits: int = 2) -> List[Optional[int]]:
    """Splits a base seed into multiple deterministic seeds."""
    if seed is None:
        return [None] * num_splits
    rng = np.random.default_rng(seed % 2**32)
    return rng.integers(
        low=0, 
        high=2**32 - 1, 
        size=num_splits,
    ).tolist()


def add_seed(seed: Optional[int], num_splits: int = 2) -> List[Optional[int]]:
    """Adds a base seed to a list of seeds."""
    if seed is None:
        return [None] * num_splits
    seeds = [(seed + i) % 2**32 for i in range(num_splits)]
    return seeds


def get_weight_scheduler(
        wup_epochs: int,
        max_weight: float = 1.0,
        start_epoch: int = 0,
        repeat: bool = False,
    ) -> callable:
    def weight_scheduler(epoch: int) -> float:
        if wup_epochs <= start_epoch or epoch > wup_epochs:
            return max_weight
        local_epoch = (epoch - start_epoch) % wup_epochs if repeat else epoch - start_epoch
        return max_weight * (local_epoch / wup_epochs)
    return weight_scheduler