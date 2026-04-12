import numpy as np

from importlib import import_module
from typing import Optional


def normalize_error(A: np.array, **kwargs):
    raise RuntimeWarning("Unsupported normalization method!")


def normalize_None(A: np.ndarray, **kwargs):
    return A


def normalize_standard(A: np.ndarray, **kwargs):
    return (A - A.mean(**kwargs)) / (A.std(**kwargs))
    

def normalize_minmax(A: np.ndarray, **kwargs):
    return (A - A.min(**kwargs)) / (A.max(**kwargs) - A.min(**kwargs))


def preprocess(X: np.ndarray, 
               Y: np.ndarray,
               normalize: Optional[str] = None,
               **kwargs):
    normalize_func = getattr(import_module(__name__), f'normalize_{normalize}', normalize_error)
    X = normalize_func(X, **kwargs)
    Y = normalize_func(Y, **kwargs)
    return X, Y


if __name__ == '__main__':
    X = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
    Y = np.array([[7, 8], [9, 10], [11, 12]], dtype=np.float32)
    print(preprocess(X, Y, normalize='standard', axis=0))
    print(preprocess(X, Y, normalize='minmax', axis=0))
    print(preprocess(X, Y, normalize=None))
    print(preprocess(X, Y, normalize='test', axis=0))