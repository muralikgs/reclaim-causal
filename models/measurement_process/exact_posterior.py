import torch 
import math
import numpy as np

from torch import Tensor
from typing import Tuple

from torch.distributions import MultivariateNormal

from models.nodags.resblock import iResBlock
from models.measurement_process.decoder import exactMeasurementChannel, linearMeasurementExact 

def lin_meas_y_to_x_map(
    D: torch.Tensor,
    Y: torch.Tensor,
    log_std: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]: 

    with torch.no_grad():
        X_tilde = Y @ D.T
        var = D @ torch.diag(log_std.exp() ** 2) @ D.T

    return X_tilde, var

def check_acceptance(
    X: torch.Tensor,
    Y: torch.Tensor,
    scm_measure: Tuple[iResBlock, "exactMeasurementChannel | linearMeasurementExact"],
    log_q_cond_dis: torch.Tensor, # log prob
    intervention_mask: torch.Tensor, # earlier - mask
):

    num_samples = X.shape[0]
    scm, measure_channel = scm_measure

    # compute the joint model distribution (this computes the log-prob)
    # compute log P(X)
    _, _, _, logpx, _ = scm.logprob(X, mask=intervention_mask, neumann_grad=False)

    # compute log P(y|X)
    logpygx = measure_channel.logprob(Y, X)
    
    log_p_joint_dis = logpx + logpygx

    # k should satisfy the following inequality
    # k Q(X) >= P(X, y)
    
    # Calculate ratio log(P/Q)
    log_ratio = log_p_joint_dis.view(-1) - log_q_cond_dis
    
    # k is the max of the ratio
    k = torch.exp(log_ratio).max()

    prob_accept = torch.exp(log_ratio - torch.log(k))

    random_u = torch.rand(num_samples, device=log_p_joint_dis.device)
    accepted_samples = random_u <= prob_accept

    return accepted_samples, k

def impute_mcmc_rejection(
    Y: torch.Tensor,
    intervention_mask: torch.Tensor, 
    scm_measure: Tuple[iResBlock, "exactMeasurementChannel | linearMeasurementExact"],
    linear_measurement_system: bool = False,
    max_repetitions: int = 1000,
    min_accept_factor: float = 0.5
):
    # Rejection sampling does not require gradients, so we disable them globally
    with torch.no_grad():
        nr, _ = Y.shape
        # Center the proposal distribution at Y (the measurement), which is a better approximation 
        # of the posterior P(X|Y) than a standard normal centered at 0.
        if linear_measurement_system:
            D = scm_measure[1].D
            log_std = scm_measure[1].log_std
            Mu, Cov = lin_meas_y_to_x_map(D, Y, log_std)
        else:
            Mu = Y 
            Std = scm_measure[1].log_std.exp()
            Cov = torch.diag(Std ** 2)

        # initially none accepted
        accepted_mask = torch.zeros(nr, dtype=torch.bool, device=Y.device)
        
        # initialize the imputed data 
        X_imputed = torch.zeros_like(Mu)

        k_av = 0
        t = 0
        
        for t in range(1, max_repetitions + 1):
            # Process only unaccepted samples
            not_accepted = ~accepted_mask
            if not not_accepted.any():
                break
                
            active_indices = torch.nonzero(not_accepted).squeeze(1)
            
            # Prepare subset inputs
            Y_sub = Y[active_indices]
            Mu_sub = Mu[active_indices]
            if intervention_mask.dim() > 1 and intervention_mask.shape[0] == nr:
                mask_sub = intervention_mask[active_indices]
            else:
                mask_sub = intervention_mask

            # Proposal distribution for this subset
            Sampling_model = MultivariateNormal(
                loc=Mu_sub,
                covariance_matrix=Cov
            )
            
            curr_samples = Sampling_model.sample()
            log_q_cond_dis = Sampling_model.log_prob(curr_samples)
            
            # Check acceptance for these candidates
            newly_accepted_bool, k = check_acceptance(
                curr_samples,
                Y_sub,
                scm_measure,
                log_q_cond_dis,
                mask_sub
            )
            
            # Update global state
            accepted_in_subset = newly_accepted_bool 
            global_accepted_indices = active_indices[accepted_in_subset]
            
            X_imputed[global_accepted_indices] = curr_samples[accepted_in_subset]
            accepted_mask[global_accepted_indices] = True
            
            k_av += k

            if accepted_mask.float().mean() >= min_accept_factor:
                break

        return X_imputed[accepted_mask], accepted_mask, t, k_av / t

def impute_langevin_dynamics(
    Y: torch.Tensor,
    intervention_mask: torch.Tensor,
    scm_measure: Tuple[iResBlock, "exactMeasurementChannel | linearMeasurementExact"],
    linear_measurement_system: bool = False,
    n_steps: int = 100,
    step_size: float = 1e-2,
    dropout: bool = False
):
    """
    Samples from the posterior P(X|Y) using Langevin Dynamics.
    X_{t+1} = X_t + step_size/2 * grad(log P(X|Y)) + sqrt(step_size) * N(0, I)
    """
    scm, measure_channel = scm_measure
    n_samples = Y.shape[0]
    
    Mu, Cov = get_mean_cov_of_sampling_dist(Y, measure_channel, linear_measurement_system)

    # Initialize X to the mean
    # X = Mu.repeat(n_samples, 1).clone().detach().requires_grad_(True)
    X = Mu.clone().detach().requires_grad_(True)

    if dropout:
        # Initialize the missing Y's to the mean
        # Compute mean ignoring zeros
        mask = Y != 0
        mean = Y.sum(dim=0) / mask.sum(dim=0).clamp(min=1)
        Y_temp = mean.repeat(n_samples, 1) * (Y == 0) + Y 
        Y_imp = Y_temp.clone().detach().requires_grad_(True)

    # # Initialize X close to Y (warm start)
    # if linear_measurement_system:
    #     D = scm_measure[1].D
    #     log_std = scm_measure[1].log_std
    #     X = Mu.clone().detach().requires_grad_(True)
    # else:
    #     X = Y.clone().detach().requires_grad_(True)
    
    # Freeze model parameters to avoid building graph for them during sampling
    # We only need gradients w.r.t input X
    with torch.no_grad():
        original_requires_grad = {}
        for p in scm.parameters():
            original_requires_grad[p] = p.requires_grad
            p.requires_grad = False
        for p in measure_channel.parameters():
            original_requires_grad[p] = p.requires_grad
            p.requires_grad = False

    try:
        for _ in range(n_steps):
            # 1. Calculate log-posterior: log P(X|Y) = log P(X) + log P(Y|X) + const
            # Using neumann_grad=True is more memory/compute efficient for gradients
            _, _, _, logpx, _ = scm.logprob(X, mask=intervention_mask, neumann_grad=True)
            logpygx = measure_channel.logprob(Y, X)
            log_joint = logpx + logpygx
            # print(logpygx.sum().item())

            # 2. Compute gradients w.r.t X
            grads = torch.autograd.grad(log_joint.sum(), X)[0]
            
            # 3. Langevin update
            with torch.no_grad():
                noise = torch.randn_like(X)
                X = X + (step_size / 2) * grads + math.sqrt(step_size) * noise
                
                # Detach and require grad for next iteration
                X = X.detach().requires_grad_(True)
                
    finally:
        # Restore original requires_grad state
        for p in scm.parameters():
            p.requires_grad = original_requires_grad.get(p, True)
        for p in measure_channel.parameters():
            p.requires_grad = original_requires_grad.get(p, True)

    return X.detach()


def get_mean_cov_of_sampling_dist(
        Y: torch.Tensor,
        meas_channel: "exactMeasurementChannel | linearMeasurementExact", 
        linear_measurement_system: bool = False,
) -> Tuple[Tensor, Tensor]:

    mean = Y

    log_std = meas_channel.log_std

    Std = log_std.exp()
    Cov = torch.diag(Std ** 2) 

    if linear_measurement_system:
        D = meas_channel.D 
        mean, Cov = lin_meas_y_to_x_map(D, mean, log_std)

    return mean, Cov

def impute_importance_sampling(
    Y: torch.Tensor,
    intervention_mask: torch.Tensor,
    scm_measure: Tuple[iResBlock, "exactMeasurementChannel | linearMeasurementExact"],
    linear_measurement_system: bool = False,
    num_particles: int = 1000,
    dropout: bool = False
):
    """
    Samples from the posterior P(X|Y) using Sampling Importance Resampling (SIR).
    """
    with torch.no_grad():

        scm, measure_channel = scm_measure

        Mu, Cov = get_mean_cov_of_sampling_dist(Y, measure_channel, linear_measurement_system)

        batch_size = Y.shape[0]
        n_nodes = Y.shape[1] if not linear_measurement_system else measure_channel.A.shape[1]

        Mu_expanded = Mu.repeat_interleave(num_particles, dim=0)
        Y_expanded = Y.repeat_interleave(num_particles, dim=0)

        # Expand mask
        if intervention_mask.dim() > 1 and intervention_mask.shape[0] == batch_size:
            mask_expanded = intervention_mask.repeat_interleave(num_particles, dim=0)
        else:
            mask_expanded = intervention_mask

        # Proposal parameters
        # Use same proposal as rejection sampling: Gaussian centered at Y with noise variance
        # Proposal distribution
        proposal_dist = MultivariateNormal(loc=Mu_expanded, covariance_matrix=Cov)
        # proposal_dist = MultivariateNormal(loc=Mu, covariance_matrix=Cov)
        
        # Sample candidates from Q(X) ~ N(Y, Sigma)
        # X_prop = proposal_dist.sample(sample_shape=torch.Size((Y_expanded.shape[0],)))
        X_prop = proposal_dist.sample()
        log_q = proposal_dist.log_prob(X_prop)


        # Compute log P(X) and log P(Y|X)
        _, _, _, logpx, _ = scm.logprob(X_prop, mask=mask_expanded, neumann_grad=False)
        if logpx.dim() > 1: logpx = logpx.squeeze()

        logpygx = measure_channel.logprob(Y_expanded, X_prop)
        if logpygx.dim() > 1: logpygx = logpygx.squeeze()
        
        # Importance weights: log w = log P(X) + log P(Y|X) - log Q(X)
        log_w = logpx + logpygx - log_q
        
        # Reshape to (batch, particles) to normalize per sample
        log_w = log_w.view(batch_size, num_particles)
        
        # Self-normalized importance sampling (SIR)
        # Compute normalized weights w_i
        max_log_w = torch.max(log_w, dim=1, keepdim=True)[0]
        # Subtract max for numerical stability
        w = torch.exp(log_w - max_log_w) 

        # Resample indices based on weights - one sample per measurement
        # torch.multinomial handles normalization internally
        indices = torch.multinomial(w, num_samples=1) # (batch, 1)

        # Gather the selected samples
        X_prop = X_prop.view(batch_size, num_particles, n_nodes)
        
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, n_nodes)
        X_selected = torch.gather(X_prop, 1, indices_expanded).squeeze(1)
        
        return X_selected