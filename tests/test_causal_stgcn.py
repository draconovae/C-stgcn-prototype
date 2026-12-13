"""
Unit and Integration Tests for Causal STGCN Engine.
Verifies dynamic wind-advection graph construction, CausalSTGCN forward passes,
do(X = x*) counterfactual interventions, and policy simulation bounds.
"""

import unittest
import torch
import pandas as pd
from src.models.causal_stgcn import CausalSTGCN
from src.processing.graph_builder import DynamicGraphBuilder
from src.engine.causal_estimator import CausalEstimator
from src.engine.intervention_policy import InterventionPolicySimulator


class TestCausalSTGCN(unittest.TestCase):
    def setUp(self):
        self.stations_df = pd.DataFrame([
            {
                "station_id": "ST01",
                "station_name": "Anand Vihar",
                "station_type": "Industrial",
                "lat": 28.647,
                "lon": 77.316,
                "base_traffic_weight": 0.9,
                "base_industrial_weight": 1.0,
            },
            {
                "station_id": "ST02",
                "station_name": "R.K. Puram",
                "station_type": "Residential",
                "lat": 28.565,
                "lon": 77.186,
                "base_traffic_weight": 0.5,
                "base_industrial_weight": 0.2,
            },
            {
                "station_id": "ST03",
                "station_name": "ITO Delhi",
                "station_type": "Traffic",
                "lat": 28.628,
                "lon": 77.241,
                "base_traffic_weight": 1.0,
                "base_industrial_weight": 0.3,
            },
            {
                "station_id": "ST04",
                "station_name": "Punjabi Bagh",
                "station_type": "Residential",
                "lat": 28.668,
                "lon": 77.135,
                "base_traffic_weight": 0.6,
                "base_industrial_weight": 0.4,
            },
        ])
        self.num_nodes = len(self.stations_df)
        self.num_features = 7
        self.hidden_dim = 32

        self.model = CausalSTGCN(
            num_features=self.num_features,
            hidden_dim=self.hidden_dim,
            out_dim=1,
            num_layers=2,
        )
        self.estimator = CausalEstimator(self.model)

    def test_graph_builder(self):
        gb = DynamicGraphBuilder(max_distance_km=25.0)
        edge_index, edge_attr = gb.build_wind_advection_graph(
            self.stations_df, wind_u=3.5, wind_v=-1.5, wind_speed=3.8
        )
        self.assertEqual(edge_index.dim(), 2)
        self.assertEqual(edge_index.size(0), 2)
        self.assertEqual(edge_attr.dim(), 2)
        self.assertEqual(edge_attr.size(1), 1)
        self.assertGreater(edge_index.size(1), 0)

    def test_model_forward_and_causal_intervention(self):
        gb = DynamicGraphBuilder()
        edge_index, edge_attr = gb.build_wind_advection_graph(
            self.stations_df, wind_u=2.0, wind_v=-1.0, wind_speed=2.2
        )
        x = torch.randn(self.num_nodes, self.num_features)

        pred_factual, h_curr = self.model(x, edge_index, edge_attr)
        self.assertEqual(pred_factual.shape, (self.num_nodes, 1))
        self.assertEqual(h_curr.shape, (self.num_nodes, self.hidden_dim))

        intervention = torch.tensor(
            [[-0.5, -0.6], [0.0, 0.0], [-0.5, 0.0], [0.0, -0.4]],
            dtype=torch.float32,
        )
        pred_cf, _ = self.model(
            x, edge_index, edge_attr, h_prev=h_curr, intervention=intervention
        )
        self.assertEqual(pred_cf.shape, (self.num_nodes, 1))

    def test_policy_simulator(self):
        sim = InterventionPolicySimulator(self.stations_df)
        delta = sim.generate_intervention_tensor(
            "COMBINED_GRAP_IV",
            reduction_intensity=0.8,
            target_zones=["ALL"],
        )
        self.assertEqual(delta.shape, (self.num_nodes, 2))
        self.assertTrue(torch.all(delta <= 0.0))
        self.assertTrue(torch.all(delta >= -1.0))


if __name__ == "__main__":
    unittest.main()