import abc
import math
import torch

from torch import nn, Tensor
from torch.nn import functional as F
from typing import Any, List, Optional

from src.methods.modules.COMIC.utils import split_seed


# -------------------------------------------------------
# LINEAR LAYER
# -------------------------------------------------------
class BayesianModule(nn.Module, abc.ABC):
    def __init__(
            self,
            in_features: int,
            out_features: int,
            seed: Optional[int] = None,
            **kwargs,
        ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.seed = seed
        self.deterministic = False
        self.map_mode = False

    @property
    def device(self):
        return next(self.parameters()).device
    
    @property
    def dtype(self):
        return next(self.parameters()).dtype
    
    @property
    def eps(self):
        return torch.finfo(next(self.parameters()).dtype).eps
    
    def get_generator(self, seed: Optional[int] = None):
        if seed is None:
            return None
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        return g
    
    def reparametrize(
            self,
            mean: Tensor, 
            logvar: Tensor,
            sampling: bool = True,
            seed: Optional[int] = None,
            num_mc_samples: Optional[int] = None,
        ) -> Tensor:
        if not(sampling):
            return mean
        
        if num_mc_samples is None or mean.ndim == 3:
            noise = torch.empty_like(mean).normal_(generator=self.get_generator(seed))
            return mean + noise * torch.exp(0.5 * logvar)

        noise = torch.randn(
            (num_mc_samples, *mean.shape),
            dtype=mean.dtype,
            device=mean.device,
            generator=self.get_generator(seed),
        )
        return mean.unsqueeze(0) + noise * torch.exp(0.5 * logvar).unsqueeze(0)
    
    @staticmethod
    def batched_linear(
            input: Tensor, 
            weight: Tensor, 
            bias: Tensor,
        ) -> Tensor:
        assert weight.ndim == 3 and bias.ndim == 2, \
            f'Expected weight to be 3D and bias to be 2D, got weight: {weight.ndim}D and bias: {bias.ndim}D.'

        if input.dim() == 2:
            input = input.unsqueeze(0).expand(weight.shape[0], -1, -1)
        elif input.dim() == 3:
            assert input.shape[0] == 1 or input.shape[0] == weight.shape[0], \
                f'Input batch size {input.shape[0]} does not match weight batch size {weight.shape[0]}.'
        
        return torch.einsum('mbi,moi->mbo', input, weight) + bias.unsqueeze(1)
    
    @staticmethod
    def kl_normal_jeffreys(
            log_alpha: Tensor, # alpha = var / mean^2
        ) -> Tensor:
        k1, k2, k3 = 0.63576, 1.87320, 1.48695
        kl_div = - k1 * F.sigmoid(k2 + k3 * log_alpha) + 0.5 * F.softplus(-log_alpha) + k1
        return kl_div

    @staticmethod
    def log_prob_jeffreys(
            value: Tensor,
        ) -> Tensor:
        eps = torch.finfo(value.dtype).eps
        return - torch.log(value.abs() + eps)

    @staticmethod
    def kl_normals(
            mean_p: Tensor,
            logvar_p: Tensor,
            mean_q: Optional[Tensor] = None,
            logvar_q: Optional[Tensor] = None,
        ) -> Tensor:
        if mean_q is None:
            mean_q = torch.zeros_like(mean_p)
        if logvar_q is None:
            logvar_q = torch.zeros_like(logvar_p)
        kl_div = 0.5 * (
            logvar_q - logvar_p
            + (logvar_p.exp() + (mean_p - mean_q).pow(2)) / logvar_q.exp()
            - 1.0
        )
        return kl_div
    
    @staticmethod
    def log_prob_normal(
            value: Tensor,
            mean: Optional[Tensor] = None,
            logvar: Optional[Tensor] = None,
        ) -> Tensor:
        if mean is None:
            mean = torch.zeros_like(value)
        if logvar is None:
            logvar = torch.zeros_like(value)
        return - 0.5 * (logvar + (value - mean).pow(2) / logvar.exp() + math.log(2 * math.pi))
    
    @staticmethod
    def clip(input: Tensor, val: float = 8.0):
        assert val > 0
        return input.clamp(min=-val, max=val)

    @abc.abstractmethod
    def get_log_dropout_rates(self) -> Tensor:
        pass

    @abc.abstractmethod
    def compute_posterior_params(self) -> List[Tensor]:
        pass
    
    @abc.abstractmethod
    def forward(self, x: Tensor, sampling: bool = False, seed: Optional[int] = None) -> Tensor:
        pass
    
    @abc.abstractmethod
    def kl_divergence(self) -> Tensor:
        pass

    @abc.abstractmethod
    def log_prior(self) -> Tensor:
        pass
    
    @property
    @abc.abstractmethod
    def num_parameters(self) -> int:
        pass
    
    def __repr__(self) -> str:
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'


class LinearNormal(BayesianModule):
    """Fully Connected Normal layer.
    """

    def __init__(
            self, 
            in_features: int, 
            out_features: int,
            init_weight: Optional[Any] = None, 
            init_bias: Optional[Any] = None, 
            init_weight_prior_logvar: Optional[Any] = None,
            init_bias_prior_logvar: Optional[Any] = None,
            prior_type_weight: str = 'scalar',
            prior_type_bias: str = 'scalar',
            learnable_prior_weight: bool = False,
            learnable_prior_bias: bool = False,
            seed: Optional[int] = None,
            **kwargs,
        ) -> None:

        super(LinearNormal, self).__init__(
            in_features=in_features,
            out_features=out_features,
            seed=seed,
            **kwargs,
        )

        # trainable params
        # weight params
        self.weight_mean = nn.Parameter(Tensor(out_features, in_features))
        self.weight_logvar = nn.Parameter(Tensor(out_features, in_features))
        self.bias_mean = nn.Parameter(Tensor(out_features))
        self.bias_logvar = nn.Parameter(Tensor(out_features))

        if prior_type_weight == 'scalar':
            self.weight_prior_logvar = nn.Parameter(Tensor(1))
        elif prior_type_weight == 'group':
            self.weight_prior_logvar = nn.Parameter(Tensor(1, in_features))
        elif prior_type_weight == 'diag':
            self.weight_prior_logvar = nn.Parameter(Tensor(out_features, in_features))
        else:
            raise ValueError(f'Unsupported weight prior type: {prior_type_weight}!')
        self.weight_prior_logvar.requires_grad_(learnable_prior_weight)

        if prior_type_bias == 'scalar':
            self.bias_prior_logvar = nn.Parameter(Tensor(1))
        elif prior_type_bias == 'diag':
            self.bias_prior_logvar = nn.Parameter(Tensor(out_features))
        else:
            raise ValueError(f'Unsupported bias prior type: {prior_type_bias}!')
        self.bias_prior_logvar.requires_grad_(learnable_prior_bias)

        # init params either random or with pretrained net
        self.reset_parameters(
            init_weight, 
            init_bias, 
            init_weight_prior_logvar, 
            init_bias_prior_logvar,
            **kwargs,
        )

    def reset_parameters(
            self, 
            init_weight: Optional[Any], 
            init_bias: Optional[Any],
            init_weight_prior_logvar: Optional[Any],
            init_bias_prior_logvar: Optional[Any],
            **kwargs,
        ) -> None:

        # init generator
        g = self.get_generator(self.seed)

        # init means
        stdv = 1. / math.sqrt(self.in_features)

        if init_weight is not None:
            self.weight_mean.data = Tensor(init_weight)
        else:
            self.weight_mean.data.normal_(0, stdv, generator=g)

        if init_bias is not None:
            self.bias_mean.data = Tensor(init_bias)
        else:
            self.bias_mean.data.fill_(0)

        # init logvars
        self.weight_logvar.data.normal_(-9, 1.e-2, generator=g)
        self.bias_logvar.data.normal_(-9, 1.e-2, generator=g)
        
        if init_weight_prior_logvar is not None:
            if isinstance(init_weight_prior_logvar, float) or isinstance(init_weight_prior_logvar, int):
                self.weight_prior_logvar.data.fill_(init_weight_prior_logvar)
            else:
                self.weight_prior_logvar.data = torch.tensor(init_weight_prior_logvar)
        else:
            prior_type_weight_logvar = kwargs.get('prior_type_weight_logvar', 'eye')
            if prior_type_weight_logvar == 'eye':
                self.weight_prior_logvar.data.fill_(0)
            elif prior_type_weight_logvar == 'kaiming':
                self.weight_prior_logvar.data.fill_(- math.log(self.in_features))
            elif prior_type_weight_logvar == 'xavier':
                self.weight_prior_logvar.data.fill_(- math.log(0.5 * (self.in_features + self.out_features))) 
            else:
                raise ValueError(f'Unsupported prior type for weight logvar: {prior_type_weight_logvar}!')

        if init_bias_prior_logvar is not None:
            if isinstance(init_bias_prior_logvar, float) or isinstance(init_bias_prior_logvar, int):
                self.bias_prior_logvar.data.fill_(init_bias_prior_logvar)
            else:
                self.bias_prior_logvar.data = torch.tensor(init_bias_prior_logvar)
        else:
            self.bias_prior_logvar.data.fill_(0)
    
    def get_log_dropout_rates(self) -> Tensor:
        return float('-inf') * torch.ones(self.out_features, self.in_features) # no prunning

    def compute_posterior_params(self) -> List[Tensor]:
        self.post_weight_mean = self.weight_mean
        self.post_weight_var = self.weight_logvar.exp()
        return self.post_weight_mean, self.post_weight_var

    def forward(self, x: Tensor, sampling: bool = False, seed: Optional[int] = None, num_mc_samples: int = 1) -> Tensor:
        if self.deterministic:
            if self.map_mode:
                return F.linear(x, self.weight_mean, self.bias_mean)

            assert self.training == False, "Flag deterministic is True. This should not be used in training."
            return F.linear(x, self.post_weight_mean, self.bias_mean)
        
        if not(self.training) and hasattr(self, 'post_weight_mean') and hasattr(self, 'post_weight_var'):
            weight_seed, bias_seed = split_seed(seed, num_splits=2)
            weight = self.reparametrize(
                self.post_weight_mean, 
                (self.post_weight_var + self.eps).log(),
                sampling=sampling, seed=weight_seed,
                num_mc_samples=num_mc_samples,
            )
            bias = self.reparametrize(
                self.bias_mean, 
                self.bias_logvar,
                sampling=sampling, seed=bias_seed,
                num_mc_samples=num_mc_samples,
            )
            return self.batched_linear(x, weight, bias)

        activations_mean = F.linear(x, self.weight_mean, self.bias_mean)
        activations_var = F.linear(x.pow(2), self.weight_logvar.exp(), self.bias_logvar.exp())
        return self.reparametrize(
            activations_mean, 
            (activations_var + self.eps).log(), 
            sampling=sampling, 
            seed=seed, 
            num_mc_samples=num_mc_samples,
        )

    def kl_divergence(self) -> Tensor: 
        # KL(q(w)||p(w)), p(w) = Normal(0, sigma^2)
        kl_weight = self.kl_normals(
            mean_p=self.weight_mean,
            logvar_p=self.weight_logvar,
            logvar_q=self.weight_prior_logvar,
        )
        kl_div = torch.sum(kl_weight)

        # KL bias
        kl_bias = self.kl_normals(
            mean_p=self.bias_mean,
            logvar_p=self.bias_logvar,
            logvar_q=self.bias_prior_logvar,
        )
        kl_div += torch.sum(kl_bias)

        return kl_div
    
    def log_prior(self):
        log_prior_weight = self.log_prob_normal(
            value=self.weight_mean,
            logvar=self.weight_prior_logvar
        )
        log_prior = torch.sum(log_prior_weight)

        log_prior_bias = self.log_prob_normal(
            value=self.bias_mean,
            logvar=self.bias_prior_logvar
        )
        log_prior += torch.sum(log_prior_bias)

        return log_prior

    @property
    def num_parameters(self) -> int:
        return self.weight_mean.numel() + self.bias_mean.numel()


class LinearVariationalDropout(BayesianModule): 
    def __init__(
            self, 
            in_features: int, 
            out_features: int,
            init_weight: Optional[Any] = None, 
            init_bias: Optional[Any] = None, 
            init_bias_prior_logvar: Optional[Any] = None,
            prior_type_bias: str = 'scalar',
            learnable_prior_bias: bool = False,
            log_dropout_rates_clip: float = 8.0,
            seed: Optional[int] = None,
            **kwargs,
        ) -> None:
        super(LinearVariationalDropout, self).__init__(
            in_features=in_features,
            out_features=out_features,
            seed=seed,
            **kwargs,
        )

        self.weight_mean = nn.Parameter(Tensor(out_features, in_features))
        self.weight_logvar = nn.Parameter(Tensor(out_features, in_features))
        self.bias_mean = nn.Parameter(Tensor(out_features))
        self.bias_logvar = nn.Parameter(Tensor(out_features))

        if prior_type_bias == 'scalar':
            self.bias_prior_logvar = nn.Parameter(Tensor(1))
        elif prior_type_bias == 'diag':
            self.bias_prior_logvar = nn.Parameter(Tensor(out_features))
        else:
            raise ValueError(f'Unsupported bias prior type: {prior_type_bias}!')
        self.bias_prior_logvar.requires_grad_(learnable_prior_bias)

        self.reset_parameters(
            init_weight, 
            init_bias, 
            init_bias_prior_logvar,
            **kwargs,
        )

        self.log_dropout_rates_clip = log_dropout_rates_clip

    def reset_parameters(
            self,
            init_weight: Optional[Any], 
            init_bias: Optional[Any], 
            init_bias_prior_logvar: Optional[Any],
            **kwargs,
        ) -> None:
        g = self.get_generator(self.seed)
        stdv = 1. / math.sqrt(self.in_features)

        if init_weight is not None:
            self.weight_mean.data = torch.tensor(init_weight)
        else:
            self.weight_mean.data.normal_(0, stdv, generator=g)

        if init_bias is not None:
            self.bias_mean.data = torch.tensor(init_bias)
        else:
            self.bias_mean.data.fill_(0.0)
        
        self.weight_logvar.data.normal_(-9, 1.e-2, generator=g)
        self.bias_logvar.data.normal_(-9, 1.e-2, generator=g)

        if init_bias_prior_logvar is not None:
            if isinstance(init_bias_prior_logvar, float) or isinstance(init_bias_prior_logvar, int):
                self.bias_prior_logvar.data.fill_(init_bias_prior_logvar)
            else:
                self.bias_prior_logvar.data = torch.tensor(init_bias_prior_logvar)
        else:
            self.bias_prior_logvar.data.fill_(0)

    def get_log_dropout_rates(self) -> Tensor:
        log_alpha_weight = self.weight_logvar - torch.log(self.weight_mean.pow(2) + self.eps)
        log_alpha_weight = self.clip(log_alpha_weight, self.log_dropout_rates_clip)
        return log_alpha_weight
    
    def compute_posterior_params(self) -> List[Tensor]:
        self.post_weight_mean = self.weight_mean
        self.post_weight_var = self.weight_logvar.exp()
        return self.post_weight_mean, self.post_weight_var
    
    def forward(self, x: Tensor, sampling: bool = False, seed: Optional[int] = None, num_mc_samples: int = 1) -> Tensor:
        if self.deterministic:
            if self.map_mode:
                return F.linear(x, self.weight_mean, self.bias_mean)

            assert self.training == False, "Flag deterministic is True. This should not be used in training."
            return F.linear(x, self.post_weight_mean, self.bias_mean)
        
        if not(self.training) and hasattr(self, 'post_weight_mean') and hasattr(self, 'post_weight_var'):
            weight_seed, bias_seed = split_seed(seed, num_splits=2)
            weight = self.reparametrize(
                self.post_weight_mean, 
                (self.post_weight_var + self.eps).log(),
                sampling=sampling, seed=weight_seed,
                num_mc_samples=num_mc_samples,
            )
            bias = self.reparametrize(
                self.bias_mean, 
                self.bias_logvar,
                sampling=sampling, seed=bias_seed,
                num_mc_samples=num_mc_samples,
            )
            return self.batched_linear(x, weight, bias)

        activations_mean = F.linear(x, self.weight_mean, self.bias_mean)
        activations_var = F.linear(x.pow(2), self.weight_logvar.exp(), self.bias_logvar.exp())
        return self.reparametrize(
            activations_mean, 
            (activations_var + self.eps).log(), 
            sampling=sampling, 
            seed=seed,
            num_mc_samples=num_mc_samples,
        )

    def kl_divergence(self):
        log_alpha_weight = self.get_log_dropout_rates()
        kl_weight= self.kl_normal_jeffreys(
            log_alpha=log_alpha_weight
        )
        kl_div = torch.sum(kl_weight)
        
        kl_bias = self.kl_normals(
            mean_p=self.bias_mean, 
            logvar_p=self.bias_logvar, 
            logvar_q=self.bias_prior_logvar
        )
        kl_div += torch.sum(kl_bias)

        return kl_div
    
    def log_prior(self):
        log_prior_weight= self.log_prob_jeffreys(
            value=self.weight_mean
        )
        log_prior = torch.sum(log_prior_weight)

        log_prior_bias = self.log_prob_normal(
            value=self.bias_mean,
            logvar=self.bias_prior_logvar
        )
        log_prior += torch.sum(log_prior_bias)

        return log_prior
    
    @property
    def num_parameters(self) -> int:
        return self.weight_mean.numel() + self.bias_mean.numel()


class LinearGroupNormalJeffreys(BayesianModule):
    """Fully Connected Group Normal-Jeffrey's layer (aka Group Variational Dropout).

    References:
    [1] Kingma, Diederik P., Tim Salimans, and Max Welling. "Variational dropout and the local reparameterization trick." NIPS (2015).
    [2] Molchanov, Dmitry, Arsenii Ashukha, and Dmitry Vetrov. "Variational Dropout Sparsifies Deep Neural Networks." ICML (2017).
    [3] Louizos, Christos, Karen Ullrich, and Max Welling. "Bayesian Compression for Deep Learning." NIPS (2017).
    """

    def __init__(
            self, 
            in_features: int, 
            out_features: int,
            init_weight: Optional[Any] = None, 
            init_bias: Optional[Any] = None, 
            init_bias_prior_logvar: Optional[Any] = None,
            prior_type_bias: str = 'scalar',
            learnable_prior_bias: bool = False,
            log_dropout_rates_clip: float = 8.0,
            seed: Optional[int] = None,
            **kwargs,
        ) -> None:

        super(LinearGroupNormalJeffreys, self).__init__(
            in_features=in_features,
            out_features=out_features,
            seed=seed,
            **kwargs,
        )

        # trainable params according to Eq.(6)
        # dropout params
        self.z_mean = nn.Parameter(Tensor(in_features))
        self.z_logvar = nn.Parameter(Tensor(in_features))  # = z_mean^2 * alpha
        # weight params
        self.weight_mean = nn.Parameter(Tensor(out_features, in_features))
        self.weight_logvar = nn.Parameter(Tensor(out_features, in_features))
        self.bias_mean = nn.Parameter(Tensor(out_features))
        self.bias_logvar = nn.Parameter(Tensor(out_features))

        if prior_type_bias == 'scalar':
            self.bias_prior_logvar = nn.Parameter(Tensor(1))
        elif prior_type_bias == 'diag':
            self.bias_prior_logvar = nn.Parameter(Tensor(out_features))
        else:
            raise ValueError(f'Unsupported bias prior type: {prior_type_bias}!')
        self.bias_prior_logvar.requires_grad_(learnable_prior_bias)

        # init params either random or with pretrained net
        self.reset_parameters(
            init_weight, 
            init_bias, 
            init_bias_prior_logvar,
            **kwargs,
        )

        self.log_dropout_rates_clip = log_dropout_rates_clip

    def reset_parameters(
            self, 
            init_weight: Optional[Any], 
            init_bias: Optional[Any],
            init_bias_prior_logvar: Optional[Any],
            **kwargs,
        ) -> None:

        # init generator
        g = self.get_generator(self.seed)

        # init means
        stdv = 1. / math.sqrt(self.in_features)

        self.z_mean.data.normal_(1, 1.e-2, generator=g)

        if init_weight is not None:
            self.weight_mean.data = torch.tensor(init_weight)
        else:
            self.weight_mean.data.normal_(0, stdv, generator=g)

        if init_bias is not None:
            self.bias_mean.data = torch.tensor(init_bias)
        else:
            self.bias_mean.data.fill_(0)

        # init logvars
        self.z_logvar.data.normal_(-9, 1.e-2, generator=g)
        self.weight_logvar.data.normal_(-9, 1.e-2, generator=g)
        self.bias_logvar.data.normal_(-9, 1.e-2, generator=g)

        if init_bias_prior_logvar is not None:
            if isinstance(init_bias_prior_logvar, float) or isinstance(init_bias_prior_logvar, int):
                self.bias_prior_logvar.data.fill_(init_bias_prior_logvar)
            else:
                self.bias_prior_logvar.data = torch.tensor(init_bias_prior_logvar)
        else:
            self.bias_prior_logvar.data.fill_(0)

    def get_log_dropout_rates(self) -> Tensor:
        log_alpha = self.z_logvar - torch.log(self.z_mean.pow(2) + self.eps)
        log_alpha = self.clip(log_alpha, self.log_dropout_rates_clip)
        return log_alpha

    def compute_posterior_params(self) -> List[Tensor]:
        weight_var, z_var = self.weight_logvar.exp(), self.z_logvar.exp()
        self.post_weight_var = self.z_mean.pow(2) * weight_var + z_var * self.weight_mean.pow(2) + z_var * weight_var
        self.post_weight_mean = self.weight_mean * self.z_mean
        return self.post_weight_mean, self.post_weight_var

    def forward(self, x: Tensor, sampling: bool = False, seed: Optional[int] = None, num_mc_samples: int = 1) -> Tensor:
        if self.deterministic:
            if self.map_mode:
                z = self.z_mean.repeat(x.shape[0], 1)
                return F.linear(x * z, self.weight_mean, self.bias_mean)
            
            assert self.training == False, "Flag deterministic is True. This should not be used in training."
            return F.linear(x, self.post_weight_mean, self.bias_mean)

        if not(self.training) and hasattr(self, 'post_weight_mean') and hasattr(self, 'post_weight_var'):
            weight_seed, bias_seed = split_seed(seed, num_splits=2)
            weight = self.reparametrize(
                self.post_weight_mean, 
                (self.post_weight_var + self.eps).log(),
                sampling=sampling, seed=weight_seed,
                num_mc_samples=num_mc_samples,
            )
            bias = self.reparametrize(
                self.bias_mean, 
                self.bias_logvar,
                sampling=sampling, seed=bias_seed,
                num_mc_samples=num_mc_samples,
            )
            return self.batched_linear(x, weight, bias)

        if x.ndim == 2:
            batch_size = x.shape[0]
            x = x.unsqueeze(0).expand(num_mc_samples, -1, -1)
        elif x.ndim == 3:
            if x.shape[0] == 1:
                x = x.expand(num_mc_samples, -1, -1)
            assert x.shape[0] == num_mc_samples, \
                f'Input batch size {x.shape[0]} does not match num_mc_samples {num_mc_samples}.'
            batch_size = x.shape[1]
        else:
            raise ValueError(f'Input tensor x must be 2D or 3D, got {x.ndim}D.')

        z_seed, output_seed = split_seed(seed, num_splits=2)
        # compute z
        # note that we reparametrize according to [2] Eq. (11) (not [1])
        z = self.reparametrize(
            self.z_mean.repeat(batch_size, 1), 
            self.z_logvar.repeat(batch_size, 1), 
            sampling=sampling, seed=z_seed,
            num_mc_samples=1,
        )
        # apply local reparametrization trick see [1] Eq. (6)
        # to the parametrisation given in [3] Eq. (6)
        xz = x * z # shape: (num_mc_samples, batch_size, in_features)
        activations_mean = F.linear(xz, self.weight_mean, self.bias_mean)
        activations_var = F.linear(xz.pow(2), self.weight_logvar.exp(), self.bias_logvar.exp())
        return self.reparametrize(
            activations_mean,
            (activations_var + self.eps).log(),
            sampling=sampling,
            seed=output_seed,
            num_mc_samples=None,
        )

    def kl_divergence(self) -> Tensor:
        # KL(q(z)||p(z))
        # we use the kl divergence approximation given by [2] Eq.(14)
        log_alpha = self.get_log_dropout_rates()
        kl_z = self.kl_normal_jeffreys(log_alpha)
        kl_div = torch.sum(kl_z)

        # KL(q(w|z)||p(w|z))
        # we use the kl divergence given by [3] Eq.(8)
        kl_weight = self.kl_normals(
            mean_p=self.weight_mean,
            logvar_p=self.weight_logvar,
        )
        kl_div += torch.sum(kl_weight)

        # KL bias
        kl_bias = self.kl_normals(
            mean_p=self.bias_mean,
            logvar_p=self.bias_logvar,
            logvar_q=self.bias_prior_logvar,
        )
        kl_div += torch.sum(kl_bias)

        return kl_div
    
    def log_prior(self) -> Tensor:
        log_prior_z = self.log_prob_jeffreys(
            value=self.z_mean
        )
        log_prior = torch.sum(log_prior_z)

        log_prior_weight = self.log_prob_normal(
            value=self.weight_mean,
        )
        log_prior += torch.sum(log_prior_weight)

        log_prior_bias = self.log_prob_normal(
            value=self.bias_mean,
            logvar=self.bias_prior_logvar
        )
        log_prior += torch.sum(log_prior_bias)

        return log_prior

    @property
    def num_parameters(self) -> int:
        return self.weight_mean.numel() + self.bias_mean.numel() + self.z_mean.numel()
    
# -------------------------------------------------------