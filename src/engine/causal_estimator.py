"""
Causal Estimator Engine.
Trains the C-STGCN model and computes structural counterfactual estimations,
Individual Treatment Effects (ITE), and Average Treatment Effects (ATE).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class CausalEstimator:
    def __init__(self, model: nn.Module, lr: float = 0.001, weight_decay: float = 1e-4):
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.criterion = nn.MSELoss()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def train_epoch(self, data_list: List[Dict]) -> float:
        """
        Trains C-STGCN over sequence of graphs with causal intervention targets.
        """
        self.model.train()
        total_loss = 0.0
        h_state = None

        for batch in data_list:
            self.optimizer.zero_grad()
            
            x = batch["x"].to(self.device)
            edge_index = batch["edge_index"].to(self.device)
            edge_weight = batch["edge_attr"].to(self.device)
            y_true = batch["y"].to(self.device)
            intervention = batch.get("intervention", torch.zeros(x.size(0), 2)).to(self.device)

            pred_y, h_state = self.model(x, edge_index, edge_weight, h_state, intervention)
            if h_state is not None:
                h_state = h_state.detach()

            loss = self.criterion(pred_y, y_true)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / max(1, len(data_list))

    def evaluate(self, data_list: List[Dict]) -> float:
        self.model.eval()
        total_loss = 0.0
        h_state = None

        with torch.no_grad():
            for batch in data_list:
                x = batch["x"].to(self.device)
                edge_index = batch["edge_index"].to(self.device)
                edge_weight = batch["edge_attr"].to(self.device)
                y_true = batch["y"].to(self.device)
                intervention = batch.get("intervention", torch.zeros(x.size(0), 2)).to(self.device)

                pred_y, h_state = self.model(x, edge_index, edge_weight, h_state, intervention)
                loss = self.criterion(pred_y, y_true)
                total_loss += loss.item()

        return total_loss / max(1, len(data_list))

    def estimate_counterfactual(self, batch: Dict, intervention_delta: torch.Tensor,
                                h_prev: torch.Tensor = None) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
        """
        Computes Counterfactual Outcome Y(do(X = x + delta)) and Treatment Effects.
        
        Args:
            batch: Data dictionary containing graph features
            intervention_delta: Tensor of shape [N, 2] indicating [Δ_traffic, Δ_industrial]
            h_prev: Previous recurrent hidden state
            
        Returns:
            factual_pred: np.ndarray [N]
            counterfactual_pred: np.ndarray [N]
            h_curr: torch.Tensor updated hidden states
        """
        self.model.eval()
        with torch.no_grad():
            x = batch["x"].to(self.device)
            edge_index = batch["edge_index"].to(self.device)
            edge_weight = batch["edge_attr"].to(self.device)
            delta = intervention_delta.to(self.device)

            # 1. Factual baseline estimation (zero intervention)
            factual_y, h_curr = self.model(x, edge_index, edge_weight, h_prev,
                                           torch.zeros_like(delta))
            
            # 2. Counterfactual outcome estimation do(X = x + Δ)
            counterfactual_y, _ = self.model(x, edge_index, edge_weight, h_prev, delta)

        return (factual_y.cpu().numpy().flatten(),
                counterfactual_y.cpu().numpy().flatten(),
                h_curr)