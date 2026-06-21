import math
import random

import numpy as np
import torch
import torch.nn as nn

from collections import defaultdict
from scipy.optimize import nnls, minimize
from itertools import cycle
from torch import Tensor
from typing import List

def fit_variances_log_barrier(
    C: np.ndarray,
    b: np.ndarray,
    sigma_min2: float = 0.0,
    mu: float = 1e-2,
    eps: float = 1e-12,
    sigma0: np.ndarray | None = None,
    maxiter: int = 500,
):
    """
    Solve: min_{sigma^2 > sigma_min2} 0.5||C sigma^2 - b||^2 - mu * sum log(sigma^2 - sigma_min2)

    C: (m, p) design matrix with rows t^{⊙2}
    b: (m,) RHS with estimated Var(t^T e)
    sigma_min2: lower floor on variance (0 is ok; set >0 if you have prior knowledge)
    mu: barrier strength (larger => pushes variances away from floor)
    eps: tiny slack to ensure strict positivity
    sigma0: optional init (p,). If None, uses a safe heuristic.
    """
    C = np.asarray(C, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    m, p = C.shape

    # Safe initialization
    if sigma0 is None:
        # crude least squares init, then clip
        # (works even if underdetermined; np.linalg.lstsq gives min-norm)
        sigma0 = np.linalg.lstsq(C, b, rcond=None)[0]
    sigma0 = np.asarray(sigma0, dtype=float).reshape(-1)

    # Enforce strictly above floor for the optimizer start
    x0 = np.maximum(sigma0, sigma_min2 + 1e-3)  # 1e-3 is just a safe initial gap
    x0 = np.maximum(x0, sigma_min2 + 10 * eps)

    # Bounds ensure sigma^2 >= sigma_min2 + eps
    bounds = [(sigma_min2 + eps, None) for _ in range(p)]

    def fun_and_grad(x):
        # residual term
        r = C @ x - b
        f = 0.5 * np.dot(r, r)

        # barrier term: -mu * sum log(x - sigma_min2)
        z = x - sigma_min2
        if np.any(z <= 0):
            return np.inf, np.zeros_like(x)

        f_bar = -mu * np.sum(np.log(z))
        f_total = f + f_bar

        # gradient
        g = C.T @ r  # grad of 0.5||r||^2
        g_bar = -mu * (1.0 / z)
        g_total = g + g_bar
        return f_total, g_total

    def fun(x):
        f, _ = fun_and_grad(x)
        return f

    def jac(x):
        _, g = fun_and_grad(x)
        return g

    res = minimize(
        fun,
        x0,
        jac=jac,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8},
    )

    if not res.success:
        raise RuntimeError(f"Barrier variance fit failed: {res.message}")

    return res.x

def nnls_l2(A, b, lam=0.0):
    """
    min_{x >= 0} ||Ax - b||^2 + lam * ||x||^2
    """
    if lam <= 0:
        return nnls(A, b)

    m, n = A.shape
    sqrt_lam = np.sqrt(lam)
    # Augmented system: [A; sqrt(lam)*I] x = [b; 0]
    A_aug = np.vstack([A, sqrt_lam * np.eye(n)])
    b_aug = np.concatenate([b, np.zeros(n)])
    return nnls(A_aug, b_aug)

class Decoder(nn.Module):
    def __init__(self, n_nodes: int, dropout: bool = False):
        super(Decoder, self).__init__()
        self.n_nodes = n_nodes
        self.dropout = dropout

    def logprob(self, y: Tensor, x: Tensor) -> Tensor:
        print(
            "The children class should populate this function based on how the log probability is computed"
        )
        return torch.zeros_like(x)

class linearMeasurementExact(Decoder):
    def __init__(
        self, 
        A: np.ndarray, 
        dropout: bool = False,
        learn_std: bool = False,
    ):
        n_measurements, n_nodes = A.shape
        super(linearMeasurementExact, self).__init__(n_nodes, dropout)

        self.register_buffer("A", torch.tensor(A, dtype=torch.float)) # measurement matrix 
        self.register_buffer("D", torch.linalg.inv(self.A.T @ self.A) @ self.A.T) # projection matrix

        log_std = torch.zeros(n_measurements, dtype=torch.float)
        if learn_std:
            self.log_std = nn.Parameter(log_std)
        else:
            self.register_buffer("log_std", log_std)

        self.dropout = dropout
        self.register_buffer("pi", torch.rand(n_measurements, dtype=torch.float))

    def construct_T_matrix(
        self, 
        eps_signal: float = 0.15, 
        delta: float = 0.2, 
        max_iter_factor: int = 500,
        extra_meas_ratio: float = 1.0,
    ) -> tuple[np.ndarray, list]:

        with torch.no_grad():
            A = self.A.detach().numpy()
            n_measurements, n_nodes = A.shape

            T = np.zeros((int(n_measurements * extra_meas_ratio), n_measurements))
            col_indices = []

            circular_iter = cycle(range(n_nodes))

            curr_row = 0
            for it in range(max_iter_factor * int(n_measurements * extra_meas_ratio)):
                # Pick a column of A
                i = next(circular_iter)

                # index of all but the i-th column of A
                i_minus_index = [True] * n_nodes
                i_minus_index[i] = False 

                # Get A_{-i}^T matrix
                M = A[:, i_minus_index].T

                # SVD of A_{-i}, vh is the transpose of the right singular vectors
                # which contains the basis vectors of the null space of A_{-i}^T
                _, _, vh = np.linalg.svd(M)
                v = vh.T 

                # Basis vectors of the null space of A_{-i}^T
                B = v[:, n_nodes-1:]
            
                # Pick a random vector u
                r = n_measurements - n_nodes + 1 # dimension of the null space of A_{-i}^T
                u = np.random.randn(r, 1) # random vector in the null space of A_{-i}^T
                t = B @ u # projection of u onto the null space of A_{-i}^T
                t = t / np.linalg.norm(t) # normalize t

                # Robustness checks
                # Condition 1: signal strength
                cond1 = (np.abs(A[:, i].T @ t) > eps_signal).squeeze()

                # Condition 2: orthogonality
                # Compute cosine similarities between t and all previously added entries in T
                if curr_row == 0:
                    cond2 = True  # always accept the first vector
                else:
                    # Only compare with the current, previously filled part of T
                    T_existing = T[:curr_row, :]
                    # All the rows are individually normalized already, so just do dot product
                    T_squared_normalized = T_existing**2 / np.linalg.norm(T_existing**2, axis=1, keepdims=True) 
                    cos_sim = (T_squared_normalized @ (t**2)/np.linalg.norm(t**2)).flatten()
                    cond2 = np.all(np.abs(cos_sim) < 1 - delta)

                # print(it, i, curr_row, cond1, cond2)
                # if both conditions are satisfied, then update T
                if cond1 and cond2:
                    T[curr_row, :] = t.squeeze()
                    curr_row += 1
                    col_indices.append(i)
                
                if curr_row == int(n_measurements * extra_meas_ratio):
                    break

            # if curr_row < int(n_measurements * extra_meas_ratio):
            #     raise ValueError(f"Could not generate enough measurement vectors: curr_row = {curr_row}, required = {int(n_measurements * extra_meas_ratio)}. Try increasing max_iter_factor.")
                    
        self.T = T[:curr_row, :] 
        self.col_indices = col_indices    

    def fit_std(
        self,
        measurements: list[np.ndarray], 
        intervention_targets: list[list[int]], 
        int_std: float = 1.0, 
        fixed_intervention: bool = False,
        mu: float = 0.01
    ):
        with torch.no_grad():
            A = self.A.detach().numpy()
            T = self.T
            col_indices = self.col_indices

            # column index to target index map 
            col_to_target = defaultdict(list)
            for i, target in enumerate(intervention_targets):
                for t in target:
                    col_to_target[t].append(i)

            # construct the b vector 
            b = np.zeros(T.shape[0])
            for i, (t, ind) in enumerate(zip(T, col_indices)):
                int_exps = col_to_target[ind]
                sampled_exp = random.choice(int_exps)

                measurement = measurements[sampled_exp]
                var_z = np.dot(measurement, t).var(ddof=1)
                var_x = int_std ** 2 if not fixed_intervention else 0
                b[i] = max(0, var_z - np.dot(t, A[:, ind])**2 * var_x)

            # # solve for sigma: min_{sigma >= 0} || T sigma - b||^2 + lam * ||sigma||^2
            # noise_var, res = nnls_l2(T**2, b, lam=lam)
            noise_var = fit_variances_log_barrier(
                C = T**2,
                b = b,
                mu = mu,
            )

        # Copy the values from the numpy ndarray noise_var to the tensor self.log_std
        # Take care of the case where self.log_std is an nn.Parameter or a registered buffer
        log_std_values = np.log(np.sqrt(noise_var + 1e-10))  # add small epsilon to avoid log(0)
        log_std_tensor = torch.from_numpy(log_std_values).to(self.log_std.device).type_as(self.log_std)
        with torch.no_grad():
            self.log_std.copy_(log_std_tensor)

    def logprob(self, y: Tensor, x: Tensor) -> Tensor:

        var = self.log_std.exp() ** 2

        mask = y == 0

        log_pygx = -(
            (y - x @ self.A.T) ** 2 / (2 * var) + 0.5 * torch.log(2 * torch.pi * var)
        )

        return (~mask * (log_pygx + (1-self.pi).log()) + mask * self.pi.log()).sum(axis=1, keepdim=True)

class exactMeasurementChannel(Decoder):
    def __init__(
        self,
        n_nodes: int,
        dropout: bool = False,  # Set to True if dropout needs to be modeled
        learn_std: bool = False,
    ):
        super(exactMeasurementChannel, self).__init__(n_nodes, dropout)

        log_std = torch.zeros(self.n_nodes, dtype=torch.float)
        if learn_std:
            self.log_std = nn.Parameter(log_std)
        else:
            self.register_buffer("log_std", log_std)
        
        self.dropout = dropout
        self.register_buffer("pi", torch.rand(n_nodes, dtype=torch.float))

    def fit_std(
        self,
        datasets: List[np.ndarray],
        intervention_targets: List[List["int | None"]],
        int_std: float = 2.0,
        fixed_intervention=False,
        mu: float = 0.05
    ):

        b = []
        T = []
        # print(type(T))
        for i in range(self.n_nodes):
            count = 0
            var = 0
            for dataset, targets in zip(datasets, intervention_targets):
                if i in targets:
                    var_y = dataset[dataset[:, i] != 0, i].var(ddof=1)
                    var_x = 0 if fixed_intervention else int_std**2

                    b.append(var_y - var_x)
                    t = np.zeros(self.n_nodes)
                    t[i] = 1
                    # print(type(T))
                    T.append(t)

        T = np.vstack(T)
        # print(T)
        # print(b)
        noise_var = fit_variances_log_barrier(
            C = T,
            b = b,
            mu = mu,
        )
        log_std_values = np.log(np.sqrt(noise_var + 1e-10))  # add small epsilon to avoid log(0)
        log_std_tensor = torch.from_numpy(log_std_values).to(self.log_std.device).type_as(self.log_std)
        with torch.no_grad():
            self.log_std.copy_(log_std_tensor)

    def logprob(self, y: Tensor, x: Tensor) -> Tensor:

        var = self.log_std.exp() ** 2

        log_pygx = -(
            (y - x) ** 2 / (2 * var) + 0.5 * torch.log(2 * torch.pi * var)
        )

        mask = y == 0

        return (~mask * (log_pygx + (1-self.pi).log()) + mask * self.pi.log()).sum(axis=1, keepdim=True)

class variationalDecoder(Decoder):
    def __init__(
        self,
        n_measurements: int,
        n_nodes: int,
        dropout: bool = False,
        n_layers: int = 1,
        hidden_dim: int = 64,
        bias: bool = False,
    ):
        super(variationalDecoder, self).__init__(n_nodes, dropout)
        self.n_measurements = n_measurements
        self.n_nodes = n_nodes
        self.dropout = dropout

        self.net = nn.Sequential()

        # Input layer: n_nodes -> hidden_dim
        self.net.add_module('input_layer', nn.Linear(
            in_features=self.n_nodes,
            out_features=hidden_dim,
            bias=bias
        ))
        self.net.add_module('input_act', nn.Tanh())

        # Hidden layers
        for i in range(n_layers):
            self.net.add_module(f'hidden_layer_{i}', nn.Linear(
                in_features=hidden_dim,
                out_features=hidden_dim,
                bias=bias
            ))
            self.net.add_module(f'hidden_act_{i}', nn.Tanh())

        # Output layer: hidden_dim -> n_measurements
        self.net.add_module('output_layer', nn.Linear(
            in_features=hidden_dim,
            out_features=self.n_measurements,
            bias=bias
        ))

        self.log_std = nn.Parameter(torch.zeros(self.n_measurements, dtype=torch.float))

    def transform(self, x: Tensor) -> Tensor:
        # x shape: (batch_size, n_nodes)
        # Output shape: (batch_size, n_measurements)
        return self.net(x)

    def logprob(self, y: Tensor, x: Tensor):
        # y shape: (batch_size, n_measurements), x shape: (batch_size, n_nodes)
        mu = self.transform(x)
        var = self.log_std.exp() ** 2  # shape: (n_measurements,)

        # Expand var to (batch_size, n_measurements) for broadcasting
        log_pygx = -(
            (y - mu) ** 2 / (2 * var) + 0.5 * torch.log(2 * torch.pi * var)
        ).sum(dim=1, keepdim=True)
        return log_pygx
