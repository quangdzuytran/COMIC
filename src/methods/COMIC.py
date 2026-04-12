import dill
import numpy as np

from copy import deepcopy
from pathlib import Path
from pprint import PrettyPrinter
from sklearn.mixture import BayesianGaussianMixture
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from typing import Optional

from src.globals import Datasamples
from src.methods.modules.COMIC.regressor import BayesLSRegressor
from src.methods.modules.COMIC.utils import (
     CausalScores, 
     get_all_causal_scores, 
     get_best_causal_scores
)
from src.utils.preprocess import preprocess


pprinter = PrettyPrinter(indent=2, sort_dicts=False)


def compute_marginal_score(
          X_train: np.ndarray,
          X_test: np.ndarray,
          model: str,
          seed: Optional[int],
          model_save_path: Optional[Path] = None,
          **kwargs,
     ):
     if model == 'std_normal':
          marg_model = None
          best_marg_score = 0.5 * np.log(2 * np.pi) + 0.5 # Constant for standardized data
     elif model == 'gmm':
          if model_save_path is not None and model_save_path.is_file():
               marg_model = dill.load(open(model_save_path, 'rb'))
          else:
               marg_model = BayesianGaussianMixture(
                    n_components=kwargs.get('gmm_n_components', 5),
                    tol=np.finfo(X_train.dtype).eps,
                    max_iter=kwargs.get('gmm_max_iters', 5000),
                    covariance_type='full',
                    weight_concentration_prior_type='dirichlet_process',
                    random_state=seed,
                    warm_start=False,
               )
               marg_model.fit(X=X_train)
               if model_save_path is not None:
                    with open(model_save_path, 'wb') as f:
                         dill.dump(marg_model, f)
          best_marg_score = - marg_model.score(X_test)
     else:
          raise ValueError(f"Unknown marginal model type: {model}")
     return best_marg_score, marg_model


def compute_conditional_score(
          X_train: np.ndarray,
          X_test: np.ndarray,
          Y_train: np.ndarray,
          Y_test: np.ndarray,
          model: str,
          seed: Optional[int],
          model_params: dict = {},
          train_params: dict = {},
          model_save_path: Optional[Path] = None,
          **kwargs
     ):
     threshold_range = np.linspace(
          start=-3, 
          stop=3, 
          num=13, 
          endpoint=True
     ).tolist() + [np.inf]
     if model == 'bnn_regressor':
          if model_save_path is not None and model_save_path.is_file():
               cond_model = BayesLSRegressor.load_from_checkpoint(model_save_path, strict=False)
          else:
               cond_model = BayesLSRegressor(
                    in_dim=X_train.shape[1],
                    out_dim=Y_train.shape[1],
                    seed=seed,
                    **model_params
               )
               cond_model.fit(
                    X=X_train, 
                    Y=Y_train, 
                    seed=seed,
                    save_path=model_save_path,
                    **train_params
               )
          if kwargs.get('bnn_prune', False):
               best_cond_score = np.inf
               best_cond_model = deepcopy(cond_model)
               for threshold in threshold_range:
                    try:
                         cond_model_ = deepcopy(cond_model)
                         cond_model_.prune(threshold=threshold)
                         cond_score = cond_model_.compute_score(
                              X=X_test, 
                              Y=Y_test, 
                              seed=seed,
                              **kwargs,
                         )
                         if best_cond_score > cond_score:
                              best_cond_score = cond_score
                              best_cond_model = deepcopy(cond_model)
                    except:
                         continue
          else:
               cond_model_ = deepcopy(cond_model)
               cond_model_.compute_posterior_params()
               best_cond_score = cond_model_.compute_score(
                    X=X_test, 
                    Y=Y_test, 
                    seed=seed,
                    **kwargs,
               )
               best_cond_model = cond_model_
     else:
          raise ValueError(f"Unknown conditional model type: {model}")
     return best_cond_score, best_cond_model


def COMIC(
          dataset: Datasamples,
          save_dir: Path,
          normalize: Optional[str] = 'standard',
          marginal_model: str = 'std_normal',
          conditional_model: str = 'bnn_regressor',
          num_random_restarts: int = 1,
          seed: int = 42,
          test_size: Optional[float] = None,
          model_params: dict = {},
          train_params: dict = {},
          verbose: bool = False,
          **kwargs,
     ):
     X, Y = dataset.cause, dataset.effect
     X, Y = preprocess(X, Y, normalize, axis=0)

     if not hasattr(model_params, 'hidden_dims'):
          hidden_dims = [int(num) for num in str(model_params.get('hidden_dims_cfg', 100)).split('-')]
          model_params['hidden_dims'] = hidden_dims

     save_dir.mkdir(parents=True, exist_ok=True)
     prune_str = 'prune' if kwargs.get('bnn_prune', False) else 'no_prune'
     if model_params.get('sample_bnn_posterior', False):
          score_cfg = f'{marginal_model}__{conditional_model}_bnn_mc_{kwargs.get("num_mc_samples", 10)}_{prune_str}'
     else:
          score_cfg = f'{marginal_model}__{conditional_model}_deterministic_{prune_str}'

     scores_save_path = save_dir / f'scores_{score_cfg}.p'
     if scores_save_path.is_file():
          with open(scores_save_path, 'rb') as f:
               prev_causal_scores = dill.load(f)
     else:
          prev_causal_scores = dict()

     causal_scores = dict()
     for _seed in tqdm(range(seed, seed + num_random_restarts), disable=not(verbose), desc='RR'):
          if _seed in prev_causal_scores.keys():
               causal_scores[_seed] = prev_causal_scores[_seed]
               continue

          if test_size is not None:
               assert 0 < test_size < 1, 'test_size must be in (0, 1)'
               X_train, X_test, Y_train, Y_test = train_test_split(
                    X, Y, test_size=test_size, random_state=_seed,
               )
               if kwargs.get('test_on_full_data', False):
                    X_test, Y_test = X, Y
          else:
               X_train, X_test, Y_train, Y_test = X, X, Y, Y
          
          models_save_dir_forward = save_dir / f'{_seed}' / 'models_forward'
          models_save_dir_forward.mkdir(parents=True, exist_ok=True)
          models_save_dir_reverse = save_dir / f'{_seed}' / 'models_reverse'
          models_save_dir_reverse.mkdir(parents=True, exist_ok=True)

          _score_X, *_ = compute_marginal_score(
               X_train=X_train,
               X_test=X_test, 
               model=marginal_model,
               seed=_seed,
               test_size=test_size,
               model_params=model_params,
               train_params=train_params,
               model_save_path=models_save_dir_forward / f'{marginal_model}_model_X.p',
               **kwargs
          )
          _score_Y_X, *_ = compute_conditional_score(
               X_train=X_train,
               X_test=X_test,
               Y_train=Y_train,
               Y_test=Y_test,
               model=conditional_model,
               seed=_seed,
               test_size=test_size,
               model_params=model_params,
               train_params=train_params,
               model_save_path=models_save_dir_forward / f'{conditional_model}_model_Y_X.p',
               **kwargs
          )
          
          _score_Y, *_ = compute_marginal_score(
               X_train=Y_train,
               X_test=Y_test,
               model=marginal_model,
               seed=_seed,
               test_size=test_size,
               model_params=model_params,
               train_params=train_params,
               model_save_path=models_save_dir_reverse / f'{marginal_model}_model_Y.p',
               **kwargs
          )
          _score_X_Y, *_ = compute_conditional_score(
               X_train=Y_train,
               X_test=Y_test,
               Y_train=X_train,
               Y_test=X_test,
               model=conditional_model,
               seed=_seed,
               test_size=test_size,
               model_params=model_params,
               train_params=train_params,
               model_save_path=models_save_dir_reverse / f'{conditional_model}_model_X_Y.p',
               **kwargs
          )

          rr_scores = CausalScores(
               score_X=_score_X,
               score_Y_X=_score_Y_X,
               score_Y=_score_Y,
               score_X_Y=_score_X_Y
          )
          causal_scores[_seed] = rr_scores

          with open(scores_save_path, 'wb') as f:
               dill.dump(causal_scores, f)
     
     [
          all_scores_X, 
          all_scores_Y_X, 
          all_scores_Y, 
          all_scores_X_Y,
     ] = get_all_causal_scores(causal_scores)
     best_causal_scores: CausalScores = get_best_causal_scores(
          all_scores_X, 
          all_scores_Y_X, 
          all_scores_Y,
          all_scores_X_Y,
     )
     if verbose:
          print('All causal scores:')
          pprinter.pprint(causal_scores)
          print('Best causal scores:')
          pprinter.pprint(best_causal_scores)
     
     score_forward = best_causal_scores.score_X + best_causal_scores.score_Y_X
     score_reverse = best_causal_scores.score_Y + best_causal_scores.score_X_Y

     score = score_reverse - score_forward
     
     return {
          'method': 'COMIC',
          'marg_score_forward': best_causal_scores.score_X,
          'cond_score_forward': best_causal_scores.score_Y_X,
          'marg_score_reverse': best_causal_scores.score_Y,
          'cond_score_reverse': best_causal_scores.score_X_Y,
          'score_forward': score_forward,
          'score_reverse': score_reverse,
          'score': score,
     }
     
     