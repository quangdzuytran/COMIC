import numpy as np
import torch

from torch import nn, Tensor
from typing import List, Optional

from src.methods.modules.COMIC.bayesian_layers import BayesianModule, LinearVariationalDropout, LinearNormal, LinearGroupNormalJeffreys
from src.methods.modules.COMIC.compression import compute_reduced_weights
from src.methods.modules.COMIC.utils import split_seed


PRIORS = {
    'N' : LinearNormal,
    'VD': LinearVariationalDropout,
    'NJ': LinearGroupNormalJeffreys,
}


class BayesNN(nn.Module):
    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            hidden_dims: List[int] = [50],
            activation: str = 'Tanh',
            prior: str = 'N',
            last_layer_only: bool = False,
            seed: Optional[int] = None,
            verbose: bool = False,
            **kwargs,
        ) -> None:
        super().__init__()
        assert prior in PRIORS.keys()

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.prior = prior
        self.seed = seed
        self.verbose = verbose
        self.layer_dims = [in_dim] + hidden_dims + [out_dim]
        self.activation_fn = getattr(nn, activation)()
        
        self.fixed_layers: List[nn.Module] = []
        self.bayes_layers: List[BayesianModule] = []
        
        for i in range(len(self.layer_dims) - 2): 
            if last_layer_only:
                fixed_layer = nn.Linear(self.layer_dims[i], self.layer_dims[i + 1])
                self.fixed_layers.append(fixed_layer)
                self.add_module(f'lin_layer_{i}', fixed_layer)
            else:
                bayes_layer = PRIORS[prior](
                    self.layer_dims[i],
                    self.layer_dims[i + 1],
                    seed=seed,
                    **kwargs,
                )
                self.bayes_layers.append(bayes_layer)
                self.add_module(f'{prior}_layer_{i}', bayes_layer)
        
        i = len(self.layer_dims) - 2
        bayes_out = PRIORS[prior](
            self.layer_dims[i],
            self.layer_dims[i + 1],
            seed=seed,
            **kwargs,
        )
        self.bayes_layers.append(bayes_out)
        self.add_module(f'{prior}_layer_{i}', bayes_out)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device
    
    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype
    
    @property
    def eps(self):
        return torch.finfo(self.dtype).eps

    def forward(self, input: Tensor, sampling: bool = False, seed: Optional[int] = None, num_mc_samples: int = 1) -> Tensor:
        x = input

        for fixed_layer in self.fixed_layers:
            x = fixed_layer(x)
            x = self.activation_fn(x)
        
        layers_seed = split_seed(seed, num_splits=len(self.bayes_layers)) if len(self.bayes_layers) > 0 else []
        num_mc_samples_list = [num_mc_samples] * len(self.bayes_layers)
        for j, (bayes_layer, _n) in enumerate(zip(self.bayes_layers, num_mc_samples_list)):
            x = bayes_layer(x, sampling=sampling, seed=(layers_seed[j] if layers_seed else None), num_mc_samples=_n)
            is_last_global = (j == len(self.bayes_layers) - 1)
            if not is_last_global:
                x = self.activation_fn(x)
        return x
    
    def enbl_map_mode(self, opt_priors: bool = False) -> None:
        for layer in self.bayes_layers:
            for param in layer.parameters():
                param.requires_grad_(False)
            
            layer.weight_mean.requires_grad_(True)
            layer.bias_mean.requires_grad_(True)

            if hasattr(layer, 'weight_prior_logvar'):
                layer.weight_prior_logvar.requires_grad_(opt_priors)
            if hasattr(layer, 'bias_prior_logvar'):
                layer.bias_prior_logvar.requires_grad_(opt_priors)
            
            layer.deterministic = True
            layer.map_mode = True

    def dsbl_map_mode(self, opt_means: bool = True, opt_priors: bool = True) -> None:
        for layer in self.bayes_layers:
            for param in layer.parameters():
                param.requires_grad_(True)
            
            layer.weight_mean.requires_grad_(opt_means)
            layer.bias_mean.requires_grad_(opt_means)

            if hasattr(layer, 'weight_prior_logvar'):
                layer.weight_prior_logvar.requires_grad_(opt_priors)
            if hasattr(layer, 'bias_prior_logvar'):
                layer.bias_prior_logvar.requires_grad_(opt_priors)
            
            layer.deterministic = False
            layer.map_mode = False
    
    def kl_divergence(self) -> Tensor:
        kl_div = 0.0
        for layer in self.bayes_layers:
            kl_div += layer.kl_divergence()
        return kl_div
    
    def log_prior(self) -> Tensor:
        log_prior = 0.0
        for layer in self.bayes_layers:
            log_prior += layer.log_prior()
        return log_prior
    
    @property
    def num_parameters(self) -> int:
        total_params = 0
        for layer in self.bayes_layers:
            total_params += layer.num_parameters
        return total_params
    
    def get_masks(self, layers: List[nn.Module], thresholds: List[float], n_last_layers: int = 1) -> List[np.float_]:
        weight_masks = []
        mask = None
        for i, (layer, threshold) in enumerate(zip(layers, thresholds)):
            if self.prior in ['NJ', 'HS']: # Linear Group
                if mask is None:
                    log_alpha = layer.get_log_dropout_rates().cpu().data.numpy()
                    mask = (log_alpha < threshold).astype(np.float_)
                else:
                    log_alpha = np.copy(next_log_alpha)
                    mask = np.copy(next_mask)
                if i < len(layers) - n_last_layers:
                    next_log_alpha = layers[i + 1].get_log_dropout_rates().cpu().data.numpy()
                    next_mask = (next_log_alpha < thresholds[i + 1]).astype(np.float_)
                else:
                    next_mask = np.ones(layer.out_features, dtype=np.float_)
                    next_log_alpha = next_mask
                weight_mask = np.expand_dims(mask, axis=0) * np.expand_dims(next_mask, axis=1)
            else:
                weight_mask = layer.get_log_dropout_rates().cpu().data.numpy() < threshold
            assert np.sum(weight_mask) > 0.0
            weight_masks.append(weight_mask.astype(np.float_))
        return weight_masks
    
    def compute_posterior_params(self, set_deterministic: bool = True) -> None:
        for layer in self.bayes_layers:
            layer.compute_posterior_params()
            layer.deterministic = set_deterministic
    
    def prune(self, threshold: float = float('inf'), set_deterministic: bool = True) -> None:
        layers = self.bayes_layers
        thresholds = [threshold] * len(self.bayes_layers)
        masks = self.get_masks(layers, thresholds, 1)
        in_precision = 64. if self.dtype == torch.double else 32.
        post_weight_means, post_weight_vars = compute_reduced_weights(layers, masks, in_precision)
        for layer, post_weight_mean, post_weight_var in zip(layers, post_weight_means, post_weight_vars):
            layer.post_weight_mean.data = Tensor(post_weight_mean).to(dtype=self.dtype, device=self.device)
            layer.post_weight_var.data = Tensor(post_weight_var).to(dtype=self.dtype, device=self.device)
            layer.deterministic = set_deterministic
