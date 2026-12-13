"""
Causal Spatiotemporal Graph Neural Network (C-STGCN).
Integrates wind-advection graph convolution with an interventional causal head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import SpatioTemporalConvLayer

class CausalSTGCN(nn.Module):
    def __init__(self, num_features: int = 7, hidden_dim: int = 64, out_dim: int = 1, num_layers: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Input feature encoder
        self.feature_encoder = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

        # Spatiotemporal Graph message passing layers
        self.st_layers = nn.ModuleList([
            SpatioTemporalConvLayer(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])

        # Interventional Causal Head:
        # Accepts the latent spatiotemporal state + intervention delta vector [Δ_traffic, Δ_industrial]
        # Estimates structural counterfactual outcome Y_counterfactual = Y(do(X = x_factual + Δ))
        self.causal_head = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, out_dim)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor,
                h_prev: torch.Tensor = None, intervention: torch.Tensor = None) -> tuple:
        """
        Args:
            x: Node features [N, num_features]
               [pm25_t, traffic_prox, industrial_prox, wind_u, wind_v, pblh, temp]
            edge_index: Graph edge indices [2, E]
            edge_weight: Graph advection edge weights [E, 1]
            h_prev: Previous hidden states [N, hidden_dim]
            intervention: Interventional delta tensor [N, 2] -> [Δ_traffic, Δ_industrial]
                          (zeros for factual baseline)

        Returns:
            pred_pm25: Estimated PM2.5 concentrations [N, 1]
            h_curr: Updated hidden representations [N, hidden_dim]
        """
        N = x.size(0)
        if h_prev is None:
            h_prev = torch.zeros(N, self.hidden_dim, device=x.device, dtype=x.dtype)

        # 1. Encode spatial covariates
        h_encoded = self.feature_encoder(x)

        # 2. Spatiotemporal Graph Convolution
        h_curr = h_prev
        for layer in self.st_layers:
            h_curr = layer(h_encoded, edge_index, edge_weight, h_curr)

        # 3. Interventional Causal Adjustment
        # If no intervention is provided, use baseline zero intervention do(X = x_factual)
        if intervention is None:
            intervention = torch.zeros(N, 2, device=x.device, dtype=x.dtype)

        # Concatenate latent structural state with policy intervention vector
        causal_input = torch.cat([h_curr, intervention], dim=-1)
        pred_pm25 = self.causal_head(causal_input)

        return pred_pm25, h_curr