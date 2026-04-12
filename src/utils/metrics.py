import numpy as np

from sklearn.metrics import roc_auc_score
from typing import List, Optional

from src.utils.data import load_ground_truths


def compute_acc(
        predictions: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> float:
    if weights is None:
        weights = np.ones_like(predictions)
    acc = np.sum((predictions > 0) * weights) / np.sum(weights)
    return acc.item()


def compute_audrc(
        predictions: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> float:
    if weights is None:
        weights = np.ones_like(predictions)
    accs = predictions > 0
    conf = np.abs(predictions)
    sort = np.argsort(conf)[::-1]
    accs_sorted = accs[sort]
    weights_sorted = weights[sort]
    accum = np.cumsum(accs_sorted * weights_sorted) / np.cumsum(weights_sorted)
    return np.mean(accum).item()


def compute_auroc(
        predictions: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> float:
    if weights is None:
        weights = np.ones_like(predictions)
    ground_truths = np.ones_like(predictions)
    return roc_auc_score(
        y_true=np.concatenate([ground_truths, - ground_truths]),
        y_score=np.concatenate([predictions, - predictions]),
        sample_weight=np.concatenate([weights, weights]),
    )


def compute_bidirectional_auroc(
        predictions: np.ndarray,   # > 0: -> & < 0: <-
        ground_truths: np.ndarray, #   1: -> &   0: <-
        weights: Optional[np.ndarray] = None,
    ) -> float:
    if weights is None:
        weights = np.ones_like(predictions)
    fwd_auroc = roc_auc_score(
        y_true=ground_truths, 
        y_score=predictions, 
        sample_weight=weights
    )
    rvs_auroc = roc_auc_score(
        y_true=np.logical_not(ground_truths), 
        y_score=- predictions, 
        sample_weight=weights
    )
    return (fwd_auroc + rvs_auroc) / 2.0


def compute_bidirectional_auroc_wrapper(
        dataset: str,
        pair_ids: List[int],
        predictions: np.ndarray,   
        weights: Optional[np.ndarray] = None,
    ) -> float:
        ground_truths = load_ground_truths(dataset=dataset, pair_ids=pair_ids)
        _predictions = np.where(ground_truths, predictions, - predictions)
        return compute_bidirectional_auroc(
            predictions=_predictions,
            ground_truths=ground_truths,
            weights=weights,
        )