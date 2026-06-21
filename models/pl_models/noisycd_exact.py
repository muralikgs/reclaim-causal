import torch 
import warnings
import numpy as np
import pytorch_lightning as pl 

from typing import Literal
from torch import Tensor

from sklearn.covariance import graphical_lasso

from utils.error_metrics import *

from models.nodags.resblock import iResBlock
from models.helper.layers.mlpLipschitz import linearLipschitz
from models.measurement_process.decoder import exactMeasurementChannel
from models.measurement_process.exact_posterior import impute_mcmc_rejection, impute_langevin_dynamics, impute_importance_sampling

def update_lipschitz(model, n_iterations):
    for m in model.modules():
        if isinstance(m, linearLipschitz):
            m.compute_weight(update=True, n_iterations=n_iterations)

# RECLAIM - REcovering Cyclic causal Links from Imprecise Measurements 
class RECLAIM_exact(pl.LightningModule):

    def __init__(
            self,
            scm: iResBlock,
            meas_process: "exactMeasurementChannel | None" = None,
            D_mat: "Tensor | None" = None,
            rho: float = 1e-2,
            lr: float = 1e-2, 
            lambda_c: float = 1e-2,
            n_lip_iterations: int = 5,
            noisy: bool = True,
            confounders: bool = False, 
            glasso_iters: int = 2,
            true_graph: 'Tensor | None' = None,
            mat_thresh: float = 0.9,
            min_accept_factor: float = 1.0,
            n_steps: int = 100,
            langevin_step_size: float = 1e-2,
            sir_num_particles: int = 500,
            linear_measurement_system: bool = False,
            sampling_type: Literal["langevin", "rejection", "sir"] = "langevin"
    ):
        super(RECLAIM_exact, self).__init__()
        self.scm = scm
        self.meas_process = meas_process
        self.register_buffer("D_mat", D_mat)
        self.mat_thresh = mat_thresh
        self.register_buffer('true_graph', true_graph)
        self.min_accept_factor = min_accept_factor
        self.sampling_type = sampling_type
        self.n_steps = n_steps
        self.langevin_step_size = langevin_step_size
        self.sir_num_particles = sir_num_particles
        self.linear_measurement_system = linear_measurement_system
        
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
            if self.sampling_type == "rejection":
                X, accepted, it, _ = impute_mcmc_rejection(
                    Y = Y, 
                    intervention_mask=masks, 
                    scm_measure=(self.scm, self.meas_process),
                    min_accept_factor=self.min_accept_factor,
                    linear_measurement_system=self.linear_measurement_system
                )
                masks = masks[accepted]
                self.log("max_reps_rejection", it)
            
            elif self.sampling_type == "langevin":
                X = impute_langevin_dynamics(
                    Y=Y,
                    intervention_mask=masks,
                    scm_measure=(self.scm, self.meas_process),
                    n_steps=self.n_steps,
                    step_size=self.langevin_step_size,
                    linear_measurement_system=self.linear_measurement_system
                )
            elif self.sampling_type == "sir":
                X = impute_importance_sampling(
                    Y=Y, 
                    intervention_mask=masks, 
                    scm_measure=(self.scm, self.meas_process),
                    num_particles=self.sir_num_particles,
                    linear_measurement_system=self.linear_measurement_system
                )

        else:
            X = Y

            if self.linear_measurement_system:
                X = Y @ self.D_mat.T

        e, loss_w_pen, loss, logpx, _ = self.scm.logprob(
            X, 
            masks, 
            lambda_c=self.lambda_c, 
            obs=False
        )
        self.log("logpx", logpx.mean(), prog_bar=True)

        if self.noisy:
            y = Y[accepted] if self.sampling_type == "rejection" else Y
            logpygx = self.meas_process.logprob(y, X).mean()
            self.log("logpygx", logpygx, prog_bar=True)

            loss -= logpygx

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
            X = impute_importance_sampling(
                    Y=Y, 
                    intervention_mask=masks, 
                    scm_measure=(self.scm, self.meas_process),
                    num_particles=self.sir_num_particles,
                    linear_measurement_system=self.linear_measurement_system
                )
            
        else:
            X = Y

            if self.linear_measurement_system:
                X = Y @ self.D_mat.T

        # print(X.shape)
        _, _, loss, _, _ = self.scm.logprob(
            X, 
            masks, 
            lambda_c=self.lambda_c, 
            obs=False
        )

        if self.noisy:
            logpygx = -self.meas_process.logprob(Y, X).mean()

            loss += logpygx

        if self.true_graph is not None: 
            est_graph = self.scm.f.get_w_adj().detach()
            shd, _ = compute_shd(self.true_graph, (est_graph > self.mat_thresh)*1.0)
            self.log("shd", shd, prog_bar=True)

        self.log("val_nll", loss, prog_bar=True)
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer
