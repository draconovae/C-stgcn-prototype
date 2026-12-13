"""
Unit Tests for Dynamic Wind-Advection Graph Builder.
Verifies directed edge construction, distance thresholding, wind alignment,
and fallback connectivity when no edges exceed the weight threshold.
"""

import unittest
import torch
import pandas as pd

from src.processing.graph_builder import DynamicGraphBuilder


class TestGraphBuilder(unittest.TestCase):
    def setUp(self):
        # West-to-east aligned stations around ~28.63 N in Delhi
        self.stations_df = pd.DataFrame([
            {
                "station_id": "ST_WEST",
                "station_name": "Punjabi Bagh",
                "station_type": "Residential",
                "lat": 28.668,
                "lon": 77.135,
            },
            {
                "station_id": "ST_MID",
                "station_name": "ITO Delhi",
                "station_type": "Traffic",
                "lat": 28.628,
                "lon": 77.241,
            },
            {
                "station_id": "ST_EAST",
                "station_name": "Anand Vihar",
                "station_type": "Industrial",
                "lat": 28.647,
                "lon": 77.316,
            },
            {
                "station_id": "ST_FAR",
                "station_name": "Far Outpost",
                "station_type": "Background",
                "lat": 29.100,
                "lon": 78.200,
            },
        ])

    def test_tensor_shapes_and_non_negative_weights(self):
        gb = DynamicGraphBuilder(max_distance_km=25.0, min_threshold=0.12)
        edge_index, edge_attr = gb.build_wind_advection_graph(
            self.stations_df, wind_u=3.0, wind_v=-1.0, wind_speed=3.16
        )

        self.assertEqual(edge_index.dtype, torch.long)
        self.assertEqual(edge_attr.dtype, torch.float32)
        self.assertEqual(edge_index.dim(), 2)
        self.assertEqual(edge_index.size(0), 2)
        self.assertEqual(edge_attr.dim(), 2)
        self.assertEqual(edge_attr.size(1), 1)
        self.assertEqual(edge_index.size(1), edge_attr.size(0))
        self.assertTrue(torch.all(edge_attr >= 0.0))

    def test_wind_direction_favors_downstream_edges(self):
        gb = DynamicGraphBuilder(
            max_distance_km=30.0,
            decay_scale_km=12.0,
            wind_weight=0.6,
            spatial_weight=0.4,
            min_threshold=0.05,
        )

        # Strong easterly flow (wind_u > 0): ST_WEST (0) -> ST_MID (1) should be stronger than ST_MID (1) -> ST_WEST (0)
        edge_index, edge_attr = gb.build_wind_advection_graph(
            self.stations_df.iloc[:3].reset_index(drop=True),
            wind_u=5.0,
            wind_v=0.0,
            wind_speed=5.0,
        )

        weights_map = {
            (int(edge_index[0, i]), int(edge_index[1, i])): float(edge_attr[i, 0])
            for i in range(edge_index.size(1))
        }

        self.assertIn((0, 1), weights_map)
        self.assertIn((1, 0), weights_map)
        self.assertGreater(weights_map[(0, 1)], weights_map[(1, 0)])

    def test_max_distance_cutoff_excludes_far_node(self):
        gb = DynamicGraphBuilder(max_distance_km=20.0, min_threshold=0.05)
        edge_index, _ = gb.build_wind_advection_graph(
            self.stations_df, wind_u=2.0, wind_v=0.0, wind_speed=2.0
        )

        far_node_idx = 3
        connected_to_far = (edge_index[0] == far_node_idx) | (edge_index[1] == far_node_idx)
        self.assertFalse(bool(torch.any(connected_to_far)))

    def test_fallback_edges_when_threshold_is_high(self):
        gb = DynamicGraphBuilder(max_distance_km=25.0, min_threshold=0.99)
        edge_index, edge_attr = gb.build_wind_advection_graph(
            self.stations_df.iloc[:3].reset_index(drop=True),
            wind_u=0.0,
            wind_v=0.0,
            wind_speed=0.0,
        )

        self.assertEqual(edge_index.size(1), 3)
        self.assertTrue(torch.allclose(edge_attr, torch.full((3, 1), 0.5)))


if __name__ == "__main__":
    unittest.main()