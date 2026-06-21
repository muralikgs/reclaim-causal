import torch 
import warnings
import numpy as np
import pytorch_lightning as pl 

from typing import Literal

from sklearn.covariance import graphical_lasso

from utils.error_metrics import *

from models.nodags.resblock import iResBlock
from models.helper.layers.mlpLipschitz import linearLipschitz

from models.measurement_process.decoder import variationalDecoder
from models.measurement_process.encoder import Encoder

from models.measurement_process.decoder import Decoder
from models.measurement_process.exact_posterior import impute_mcmc_rejection, impute_langevin_dynamics

def update_lipschitz(model, n_iterations):
    for m in model.modules():
        if isinstance(m, linearLipschitz):
            m.compute_weight(update=True, n_iterations=n_iterations)

# RECLAIM - REcovering Cyclic causal Links from Imprecise Measurements 
class RECLAIM(pl.LightningModule):

    def __init__(
            self,
            scm: iResBlock,
            meas_process: Decoder,
            encoder: Encoder,
            rho: float = 1e-2,
            lr: float = 1e-2, 
            lambda_c: float = 1e-2,
            n_lip_iterations: int = 5,
            noisy: bool = True,
            confounders: bool = False, 
            glasso_iters: int = 2,
            true_graph: 'np.ndarray | None' = None,
            mat_thresh: float = 0.9,
    ):
        super(RECLAIM, self).__init__()
        self.scm = scm
        self.meas_process = meas_process
        self.encoder = encoder
        self.mat_thresh = mat_thresh
        self.register_buffer('true_graph', true_graph)

        # training parameters
        self.lr = lr 
        self.lambda_c = lambda_c 
        self.rho = rho
        self.n_lip_iterations = n_lip_iterations
        self.confounders = confounders
        self.noisy = noisy
        self.glasso_iters = glasso_iters

    def on_train_batch_start(self, batch, batch_idx):
        
        data = batch[0]["batch"]
        loc_id = batch[0]["local_idx"]

        # At the beginning of each interventional experiment, the precision matrix and the covariance 
        # matrices are computed for the marginal distribution of the non-intervened variables
        if loc_id == 0 and self.confounders:
            _, masks = data
            intervened_nodes = (masks[0] == 0).nonzero().view(-1).cpu().numpy()
            if len(intervened_nodes) == 0:
                intervened_nodes = [None]
            
            self.scm.generate_current_distribution_params(intervened_nodes)


    def training_step(self, batch, batch_idx):

        data = batch[0]["batch"]

        Y, masks = data # each batch contains (measurements, intervention_masks)

        if self.noisy:
            X = self.encoder.sample(Y)

        else:
            X = Y

        e, loss_w_pen, loss, logpx, _ = self.scm.logprob(
            X, 
            masks, 
            lambda_c=self.lambda_c, 
            obs=False
        )
        self.log("logpx", logpx.mean(), prog_bar=True)

        if self.noisy:
            logpygx = self.meas_process.logprob(Y, X).mean()
            self.log("logpygx", logpygx, prog_bar=True)

            loss -= logpygx
            loss_w_pen -= logpygx

            # logpxgy = self.encoder.logprob(Y, X).mean()
            # self.log("logpxgy", logpxgy, prog_bar=True)
            
            # loss += logpxgy
            # loss_w_pen += logpxgy

        if self.confounders:

            with torch.no_grad():
                observational_mask = masks == 1
                n_observed = observational_mask[0].sum()
                marginal_e = e[observational_mask].view(e.shape[0], n_observed)
                S = np.cov(marginal_e.detach().cpu().numpy().T)
        
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # Ignore all warnings
                    cov, prec = graphical_lasso(S, alpha=self.rho, max_iter=self.glasso_iters)

                self.scm.inter_cov_mat = torch.tensor(cov, dtype=torch.float, device=self.scm.inter_cov_mat.device)
                self.scm.inter_prec_mat = torch.tensor(prec, dtype=torch.float, device=self.scm.inter_prec_mat.device)                

        self.log("nll", loss, prog_bar=True)

        return loss_w_pen
    
    def on_train_batch_end(self, outputs, batch, batch_idx):

        update_lipschitz(self.scm, n_iterations=self.n_lip_iterations)

        data = batch[0]["batch"]
        loc_id = batch[0]["local_idx"]
        max_len = batch[0]["local_max_len"]

        # At the end of each interventional experiment, the precision matrix and the covariance 
        # matrices of the full distribution is updated
        if loc_id == max_len-1 and self.confounders:
            _, masks = data
            intervened_nodes = (masks[0] == 0).nonzero().view(-1).cpu().numpy()
            if len(intervened_nodes) == 0:
                intervened_nodes = [None]
            
            self.scm.update_distribution_params(intervened_nodes)

    def on_validation_batch_start(self, batch, batch_idx):
        
        data = batch[0]["batch"]
        loc_id = batch[0]["local_idx"]

        # At the beginning of each interventional experiment, the precision matrix and the covariance 
        # matrices are computed for the marginal distribution of the non-intervened variables
        if loc_id == 0:
            _, masks = data
            intervened_nodes = (masks[0] == 0).nonzero().view(-1).cpu().numpy()
            if len(intervened_nodes) == 0:
                intervened_nodes = [None]
            
            self.scm.generate_current_distribution_params(intervened_nodes)

    def validation_step(self, batch, batch_idx):

        data = batch[0]["batch"]

        Y, masks = data # each batch contains (X_clean, intervention_masks, X_noisy)

        if self.noisy:
            X = self.encoder.sample(Y)

        else:
            X = Y

        _, _, loss, _, _ = self.scm.logprob(
            X, 
            masks, 
            lambda_c=self.lambda_c, 
            obs=False
        )

        if self.noisy:
            logpygx = self.meas_process.logprob(Y, X).mean()

            loss -= logpygx

            # logpxgy = self.encoder.logprob(Y, X).mean()
            
            # loss += logpxgy

        _, _, loss, _, _ = self.scm.logprob(
            X, 
            masks, 
            lambda_c=self.lambda_c, 
            obs=False
        )

        if self.true_graph is not None: 
            est_graph = self.scm.f.get_w_adj().detach()
            shd, _ = compute_shd(self.true_graph, (est_graph > self.mat_thresh)*1.0)
            self.log("shd", shd, prog_bar=True)


        self.log("val_nll", loss, prog_bar=True)
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer
