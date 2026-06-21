import torch 
import math
import torch.nn as nn 
import numpy as np

from typing import List
from torch import Tensor
from torch.distributions import MultivariateNormal

class Encoder(nn.Module):

    def __init__(
            self, 
            n_measurements: int,
            n_nodes: int,
            dropout: bool = False,
            bias: bool = False,
            n_layers: int = 1,
            hidden_dim: int = 64
    ):  
        super(Encoder, self).__init__()
        self.n_measurements = n_measurements
        self.n_nodes = n_nodes
        self.dropout = dropout 

        self.mu = nn.Sequential()

        # first layer
        self.mu.add_module('input_layer', nn.Linear(
            in_features=self.n_measurements, 
            out_features=hidden_dim,
            bias=bias
        ))
        self.mu.add_module('input_act', nn.Tanh())

        # hidden layers 
        for i in range(n_layers):
            self.mu.add_module(f'hidden_layer_{i}', nn.Linear(
                in_features=hidden_dim, 
                out_features=hidden_dim,
                bias=bias
            ))
            self.mu.add_module(f'hidden_act_{i}', nn.Tanh())
        
        # output layer
        self.mu.add_module('output_layer', nn.Linear(
            in_features=hidden_dim, 
            out_features=self.n_nodes,
            bias=bias
        ))

        self.log_sigma = nn.Sequential()

        # first layer
        self.log_sigma.add_module('input_layer', nn.Linear(
            in_features=self.n_measurements, 
            out_features=hidden_dim,
            bias=bias
        ))
        self.log_sigma.add_module('input_act', nn.Tanh())

        # hidden layers 
        for i in range(n_layers):
            self.log_sigma.add_module(f'hidden_layer_{i}', nn.Linear(
                in_features=hidden_dim, 
                out_features=hidden_dim,
                bias=bias
            ))
            self.log_sigma.add_module(f'hidden_act_{i}', nn.Tanh())
        
        # output layer
        self.log_sigma.add_module('output_layer', nn.Linear(
            in_features=hidden_dim, 
            out_features=self.n_nodes,
            bias=bias
        ))

    def sample(self, y:Tensor):

        mu_y = self.mu(y)
        std_y = self.log_sigma(y).exp()

        z = torch.randn_like(mu_y)

        return mu_y + z * std_y

    def logprob(self, y:Tensor, x: Tensor):

        mu_y = self.mu(y)
        var_y = self.log_sigma(y).exp() ** 2

        log_qxgy = -((x - mu_y)**2 / (2 * var_y) + 0.5 * torch.log( 2 * torch.pi * var_y )).sum(dim=1, keepdim=True)

        return log_qxgy