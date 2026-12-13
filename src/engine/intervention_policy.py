"""
Intervention Policy Simulator Module.
Translates policy scenarios into localized intervention tensors and calculates
policy impacts, cost-benefit trade-offs, and treatment effects.
"""

import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

class InterventionPolicySimulator:
    def __init__(self, station_meta: pd.DataFrame):
        self.station_meta = station_meta.copy()
        self.num_nodes = len(self.station_meta)

    def generate_intervention_tensor(self, scenario_type: str, reduction_intensity: float = 0.5,
                                     target_zones: List[str] = None, target_station_ids: List[str] = None) -> torch.Tensor:
        """
        Generates an intervention tensor delta [N, 2] -> [Δ_traffic, Δ_industrial].
        Negative values indicate reductions.
        """
        # Initialize delta tensor [N, 2]
        delta = torch.zeros(self.num_nodes, 2, dtype=torch.float32)

        for i, row in self.station_meta.iterrows():
            st_id = row['station_id']
            st_type = row['station_type']
            
            # Check spatial targeting
            is_targeted = True
            if target_station_ids is not None:
                is_targeted = (st_id in target_station_ids)

            if is_targeted:
                if scenario_type == "traffic_restriction":
                    # e.g., Odd-Even, EV zones, public transit prioritization
                    base_traffic = row.get('base_traffic_weight', 0.5)
                    delta[i, 0] = -reduction_intensity * base_traffic
                elif scenario_type == "industrial_curb":
                    # e.g., GRAP Stage IV industrial shutdowns, brick kiln restrictions
                    base_ind = row.get('base_industrial_weight', 0.5)
                    delta[i, 1] = -reduction_intensity * base_ind
                elif scenario_type == "combined_grap":
                    # Combined emergency action plan (GRAP IV)
                    base_traffic = row.get('base_traffic_weight', 0.5)
                    base_ind = row.get('base_industrial_weight', 0.5)
                    delta[i, 0] = -(reduction_intensity * 0.8) * base_traffic
                    delta[i, 1] = -reduction_intensity * base_ind
                elif scenario_type == "targeted_traffic_hubs":
                    # Target only Traffic stations
                    if st_type == "Traffic":
                        base_traffic = row.get('base_traffic_weight', 0.5)
                        delta[i, 0] = -reduction_intensity * base_traffic
                elif scenario_type == "targeted_industrial_zones":
                    # Target only Industrial stations
                    if st_type == "Industrial":
                        base_ind = row.get('base_industrial_weight', 0.5)
                        delta[i, 1] = -reduction_intensity * base_ind

        return delta

    def compute_policy_metrics(self, stations: List[str], factual_pm25: np.ndarray,
                               cf_pm25: np.ndarray, intervention_delta: torch.Tensor) -> Dict:
        """
        Calculates aggregate and per-node causal treatment effects and policy effectiveness.
        """
        ite = cf_pm25 - factual_pm25  # Individual Treatment Effect (usually negative for reduction)
        ate = np.mean(ite)           # Average Treatment Effect
        pct_reduction = (ite / np.maximum(factual_pm25, 1.0)) * 100.0
        mean_pct_reduction = np.mean(pct_reduction)

        # Cost proxy formulation based on intervention magnitude
        traffic_reduction_sum = float(torch.sum(torch.abs(intervention_delta[:, 0])).item())
        industrial_reduction_sum = float(torch.sum(torch.abs(intervention_delta[:, 1])).item())
        economic_cost_score = (traffic_reduction_sum * 1.5) + (industrial_reduction_sum * 2.5)

        # Cost-effectiveness index (reduction per cost unit)
        abatement_efficiency = abs(ate) / max(0.1, economic_cost_score)

        node_metrics = []
        for idx, st_id in enumerate(stations):
            node_metrics.append({
                "station_id": st_id,
                "factual_pm25": float(factual_pm25[idx]),
                "counterfactual_pm25": float(cf_pm25[idx]),
                "ite": float(ite[idx]),
                "pct_change": float(pct_reduction[idx]),
                "traffic_delta": float(intervention_delta[idx, 0].item()),
                "industrial_delta": float(intervention_delta[idx, 1].item())
            })

        return {
            "average_treatment_effect": float(ate),
            "mean_percentage_reduction": float(mean_pct_reduction),
            "max_reduction": float(np.min(ite)),  # Most negative
            "economic_cost_score": round(economic_cost_score, 2),
            "abatement_efficiency": round(abatement_efficiency, 4),
            "node_level_effects": pd.DataFrame(node_metrics)
        }