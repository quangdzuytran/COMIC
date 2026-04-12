import lightning as L
import logging
import numpy as np
import os
import tempfile
import torch
import warnings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from torch import Tensor
from torch.nn import functional as F
from torch.distributions import Normal
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset, random_split
from typing import List, Optional, Union

from src.methods.modules.COMIC.bayesian_net import BayesNN
from src.methods.modules.COMIC.utils import set_seed, get_weight_scheduler


class BayesLSRegressor(L.LightningModule):
    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            hidden_dims: List[int] = [50],
            activation: str = 'Tanh',
            prior: str = 'VD',
            seed: int = 0,
            device: str = 'cpu',
            use_double: bool = False,
            verbose: bool = False,
            sample_bnn_posterior: bool = False,
            **kwargs,
        ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.net = BayesNN(
            in_dim=in_dim, 
            out_dim=(2 * out_dim),
            hidden_dims=hidden_dims,
            activation=activation,
            prior=prior,
            seed=seed,
            verbose=verbose,
            **kwargs,
        )
        self.add_module('net', self.net)
        self.positive_link = torch.exp
        self.pretrn_mode = None
        self.to(device=device, dtype=torch.double if use_double else torch.float)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device
    
    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype
    
    @property
    def eps(self):
        return torch.finfo(self.dtype).eps

    def get_generator(self, seed: Optional[int] = None):
        if seed is None:
            return None
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        return g
    
    def reparametrize(
            self,
            mean: Tensor, 
            scale: Tensor,
            sampling: bool = True,
            seed: Optional[int] = None,
        ) -> Tensor:
        if sampling:
            g = self.get_generator(seed)
            noise = torch.empty_like(mean).normal_(generator=g)
            return mean + scale * noise
        else:
            return mean
    
    def forward(self, x: Tensor, seed: Optional[int] = None, num_mc_samples: int = 1) -> List[Tensor]:
        x = x.unsqueeze(0)

        output = self.net(
            x, 
            sampling=(self.training or self.hparams.sample_bnn_posterior), 
            seed=seed,
            num_mc_samples=num_mc_samples,
        )
        mean, log_scale = torch.split(
            output, 
            split_size_or_sections=self.hparams.out_dim, 
            dim=-1
        )
        scale = self.positive_link(log_scale)

        return mean, scale
    
    def kld_params(
            self,
        ) -> Tensor:
        kld = self.net.kl_divergence()
        return kld
    
    def log_prior_params(
            self,
        ) -> Tensor:
        log_prior = self.net.log_prior()
        return log_prior
    
    def params_loss(
            self,
        ) -> Tensor:
        if self.pretrn_mode == 'map':
            params_loss = - self.log_prior_params()
        else:
            params_loss = self.kld_params()
        return params_loss
    
    def enbl_pretrn(self, pretrn_mode: str, opt_priors: bool = True) -> None:
        self.pretrn_mode = pretrn_mode
        self.net.enbl_map_mode(opt_priors=opt_priors)

    def dsbl_pretrn(self, opt_means: bool = True, opt_priors: bool = False) -> None:
        self.pretrn_mode = None
        self.net.dsbl_map_mode(opt_means=opt_means, opt_priors=opt_priors)
    
    def neg_log_lh(
        self,
        mean: Tensor,
        scale: Tensor,
        target: Tensor,
    ) -> Tensor:
        assert mean.ndim == scale.ndim == 3, \
            f'Mean and scale must be 3D tensors, got {mean.ndim}D and {scale.ndim}D.'
        dist = Normal(loc=mean, scale=scale)
        target = target.unsqueeze(0).expand(mean.shape[0], -1, -1)
        neg_ll = - dist.log_prob(target).mean(dim=0).sum()
        return neg_ll
    
    def training_step(self, batch, batch_idx) -> Tensor:
        X, Y = batch
        self.train()
        num_samples = Y.shape[0]
        num_mc_samples = self.hparams.get('num_train_mc_samples', 1) if not(self.pretrn_mode) else 1
        seed = self.hparams.seed + self.current_epoch if self.hparams.seed is not None else None
        params_loss_wt = self.params_loss_wt(self.current_epoch)

        mean, scale = self.forward(X, seed=seed, num_mc_samples=num_mc_samples)

        neg_log_lh = self.neg_log_lh(mean=mean, scale=scale, target=Y)
        params_loss = self.params_loss()
        loss = neg_log_lh + params_loss_wt * params_loss
        loss = loss / num_samples

        self.log('train_neg_log_lh', neg_log_lh, on_step=True, on_epoch=True)
        self.log('train_params_loss', params_loss, on_step=True, on_epoch=True)
        self.log('train_loss', loss, on_step=True, on_epoch=True)
        self.log('train_params_loss_wt', params_loss_wt, on_step=True, on_epoch=True)
        return loss
    
    def validation_step(self, batch, batch_idx) -> Tensor:
        X, Y = batch
        self.eval()
        seed = self.hparams.seed + self.current_epoch if self.hparams.seed is not None else None
        self.compute_posterior_params()
        num_mc_samples = self.hparams.get('num_valid_mc_samples', 1) if not(self.pretrn_mode) else 1

        valid_loss = self.compute_score(
            X=X, 
            Y=Y,
            seed=seed,
            num_mc_samples=num_mc_samples,
        )
        self.log('valid_loss', valid_loss, on_step=False, on_epoch=True)
        return valid_loss
    
    def configure_optimizers(self) -> dict:
        assert hasattr(self, 'lr')
        assert hasattr(self, 'lr_min')
        assert hasattr(self, 'max_epochs')
        assert hasattr(self, 'min_epochs')
        optimizer = Adam(self.parameters(), lr=self.lr)
        scheduler = CosineAnnealingLR(optimizer=optimizer, T_max=self.max_epochs, eta_min=self.lr_min)
        return {
            "optimizer": optimizer, 
            "lr_scheduler": scheduler, 
        }
    
    def _fit(
            self,
            X: np.ndarray,
            Y: np.ndarray,
            max_epochs: int = 2500,
            wup_epochs: int = 250,
            early_stopping: bool = False,
            batch_size: Optional[int] = None,
            lr: float = 1e-2,
            lr_min: Optional[float] = 1e-6,
            seed: Optional[int] = None,
            save_path: Optional[str] = None,
            save_checkpoints: bool = False,
            ckpt_dir: Optional[str] = None,
            load_best: bool = False,
            **kwargs,
        ):
        logging.getLogger('lightning').setLevel(0)
        logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.WARNING)
        logging.getLogger("lightning.pytorch.accelerators.cuda").setLevel(logging.WARNING)
        if seed is not None:
            set_seed(seed)
            g = torch.Generator()
            g.manual_seed(seed)
        else:
            g = None
        N = X.shape[0]
        X, Y = torch.from_numpy(X).to(device=self.device, dtype=self.dtype), \
               torch.from_numpy(Y).to(device=self.device, dtype=self.dtype)
        
        self.lr = lr
        self.lr_min = lr_min if lr_min is not None else lr
        self.max_epochs = max_epochs
        self.min_epochs = kwargs.get('min_epochs', 0) 

        max_params_loss_wt = kwargs.get('max_params_loss_wt', 1.0)
        wup_start_epoch = kwargs.get('wup_start_epoch', 0)
        wup_repeat = kwargs.get('wup_repeat', False)
        self.params_loss_wt = get_weight_scheduler(
            wup_epochs=wup_epochs,
            max_weight=max_params_loss_wt,
            start_epoch=wup_start_epoch,
            repeat=wup_repeat,
        )

        dataset = TensorDataset(X, Y)
        callbacks = []

        if save_checkpoints:
            dirpath = ckpt_dir or tempfile.mkdtemp(prefix="bnn_ckpts_")
            save_top_k = 1
            checkpoint_cb = ModelCheckpoint(
                monitor="valid_loss",
                mode="min",
                save_top_k=save_top_k,
                save_last=False,
                dirpath=dirpath,
                filename="best-{epoch:04d}-{valid_loss:.6f}",
                auto_insert_metric_name=False,
            )
            callbacks.append(checkpoint_cb)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if early_stopping:
                valid_size = kwargs.get('valid_size', 0.2)
                if 0.0 < valid_size < 1.0:
                    N_valid = int(N * valid_size)
                    N_train = N - N_valid
                    train, valid = random_split(dataset, [N_train, N_valid], generator=g)
                else:
                    N_train = N_valid = N
                    train, valid = dataset, dataset
                
                if batch_size is None:
                    train_batch_size, valid_batch_size = N_train, N_valid
                else:
                    train_batch_size = valid_batch_size = batch_size
                
                train_dataloader = DataLoader(train, batch_size=train_batch_size, shuffle=True, generator=g)
                if kwargs.get('full_dataset_valid', False):
                    valid_dataloader = DataLoader(dataset, batch_size=(batch_size or N), generator=g)
                else:
                    valid_dataloader = DataLoader(valid, batch_size=valid_batch_size, generator=g)
                
                early_stopping = EarlyStopping(
                    mode='min',
                    monitor='valid_loss',
                    patience=3,
                    verbose=self.hparams.verbose,
                    check_on_train_epoch_end=False,
                )
                callbacks.append(early_stopping)
            else:
                if batch_size is None:
                    batch_size = N
                train_dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=g)
                valid_dataloader = DataLoader(dataset, batch_size=batch_size, generator=g)
            
            trainer = L.Trainer(
                accelerator=self.hparams.device,
                max_epochs=self.max_epochs,
                min_epochs=self.min_epochs,
                enable_checkpointing=save_checkpoints,
                enable_progress_bar=self.hparams.verbose,
                enable_model_summary=self.hparams.verbose,
                callbacks=callbacks,
                deterministic=True,
                detect_anomaly=False,
                logger=self.hparams.verbose,
                check_val_every_n_epoch=1 if (self.hparams.verbose or early_stopping or save_checkpoints) else max_epochs,
            )
            trainer.fit(model=self, train_dataloaders=train_dataloader, val_dataloaders=valid_dataloader)
            if trainer.state.status == 'interrupted':
                raise InterruptedError('The trainer is interrupted!')

            self.best_valid_loss = None
            self.best_model_path = None
            if save_checkpoints and checkpoint_cb.best_model_score is not None:
                self.best_valid_loss = float(checkpoint_cb.best_model_score.item())
            if save_checkpoints and checkpoint_cb.best_model_path is not None and checkpoint_cb.best_model_path != "":
                self.best_model_path = checkpoint_cb.best_model_path

            if save_checkpoints and load_best and self.best_model_path:
                ckpt = torch.load(self.best_model_path, map_location=self.device)
                state_dict = ckpt.get("state_dict", ckpt)
                self.load_state_dict(state_dict, strict=False)

            if save_path:
                trainer.save_checkpoint(save_path, weights_only=False)
    
    def fit(
            self,
            X: np.ndarray,
            Y: np.ndarray,
            max_epochs: int = 2500,
            wup_epochs: int = 250,
            early_stopping: bool = False,
            batch_size: Optional[int] = None,
            lr: float = 1e-2,
            lr_min: Optional[float] = 1e-6,
            seed: Optional[int] = None,
            save_path: Optional[str] = None,
            save_checkpoints: bool = False,
            ckpt_dir: Optional[str] = None,
            load_best: bool = False,
            pretrn_mode: Optional[str] = None,
            pretrn_train_params: dict = dict(
                max_epochs=2500,
                wup_epochs=250,
                early_stopping=False,
                batch_size=None,
                lr=1e-2,
                lr_min=1e-6,
                seed=None,
                save_path=None,
            ),
            opt_priors_in_pretrn: bool = True,
            opt_means_aft_pretrn: bool = False,
            opt_priors_aft_pretrn: bool = True,
            **kwargs,
        ) -> None:
        if pretrn_mode is not None:
            self.enbl_pretrn(
                pretrn_mode=pretrn_mode,
                opt_priors=opt_priors_in_pretrn,
            )
            self._fit(
                X=X, 
                Y=Y, 
                **pretrn_train_params,
            )
            self.dsbl_pretrn(
                opt_means=opt_means_aft_pretrn,
                opt_priors=opt_priors_aft_pretrn,
            )
        self._fit(
            X=X,
            Y=Y, 
            max_epochs=max_epochs, 
            wup_epochs=wup_epochs, 
            early_stopping=early_stopping, 
            batch_size=batch_size, 
            lr=lr, 
            lr_min=lr_min, 
            seed=seed, 
            save_path=save_path,
            save_checkpoints=save_checkpoints,
            ckpt_dir=ckpt_dir,
            load_best=load_best,
            **kwargs,
        )

    def compute_posterior_params(self) -> None:
        set_deterministic = not(self.hparams.sample_bnn_posterior)
        self.net.compute_posterior_params(set_deterministic=set_deterministic)

    def prune(self, threshold: float = np.inf) -> None:
        set_deterministic = not(self.hparams.sample_bnn_posterior)
        self.net.prune(threshold=threshold, set_deterministic=set_deterministic)
    
    @torch.no_grad()
    def compute_score(
            self, 
            X: Union[np.ndarray, Tensor],
            Y: Union[np.ndarray, Tensor], 
            seed: Optional[int] = None,
            **kwargs,
        ) -> float:
        self.eval()
        set_seed(seed)
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X)
        if isinstance(Y, np.ndarray):
            Y = torch.from_numpy(Y)
        X = X.to(device=self.device, dtype=self.dtype)
        Y = Y.to(device=self.device, dtype=self.dtype)
        num_samples = Y.shape[0]

        if self.hparams.sample_bnn_posterior:
            num_mc_samples = kwargs.get('num_mc_samples', 10)
        else:
            num_mc_samples = 1
        mean, scale = self.forward(X, seed=seed, num_mc_samples=num_mc_samples)
        score = self.neg_log_lh(mean=mean, scale=scale, target=Y) + self.params_loss()
        score = score / num_samples
        return score.cpu().item()
    
    @torch.no_grad()
    def sample(
            self, 
            X: np.ndarray, 
            seed: Optional[int] = None,
            num_mc_samples: int = 1,
            **kwargs,
        ) -> np.ndarray:
        self.eval()
        set_seed(seed)
        X = torch.from_numpy(X).to(device=self.device, dtype=self.dtype)
        mean, scale = self.forward(X, seed=seed, num_mc_samples=num_mc_samples)
        dist = Normal(loc=mean, scale=scale)
        samples = dist.sample()
        return samples.cpu().numpy()
    
    @torch.no_grad()
    def predict(
            self, 
            X: Union[np.ndarray, Tensor], 
            seed: Optional[int] = None,
            num_mc_samples: int = 1,
            **kwargs,
        ) -> Union[np.ndarray, Tensor]:
        self.eval()
        set_seed(seed)
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X)
            return_numpy = True
        else:
            return_numpy = False
        X = X.to(device=self.device, dtype=self.dtype)

        mean, scale = self.forward(X, seed=seed, num_mc_samples=num_mc_samples)
        pred_mean = mean.mean(dim=0)
        pred_var_aleatoric = scale.pow(2).mean(dim=0)
        pred_var_epistemic = mean.var(dim=0)
        pred_var = pred_var_aleatoric + pred_var_epistemic

        pred_scale_aleatoric = pred_var_aleatoric.sqrt()
        pred_scale_epistemic = pred_var_epistemic.sqrt()
        pred_scale = pred_var.sqrt()

        if return_numpy:
            pred_mean = pred_mean.cpu().numpy()
            pred_scale = pred_scale.cpu().numpy()
            pred_scale_aleatoric = pred_scale_aleatoric.cpu().numpy()
            pred_scale_epistemic = pred_scale_epistemic.cpu().numpy()
        return pred_mean, pred_scale, pred_scale_aleatoric, pred_scale_epistemic

