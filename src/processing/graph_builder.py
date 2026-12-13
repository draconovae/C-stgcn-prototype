"""
Dynamic Graph Builder Module.
Constructs spatiotemporal directed graphs where edge weights represent physical
wind advection and spatial proximity between air-quality monitoring stations.
"""

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class DynamicGraphBuilder:
    def __init__(self, max_distance_km: float = 25.0,
                 decay_scale_km: float = 10.0,
                 wind_weight: float = 0.45,
                 spatial_weight: float = 0.55,
                 min_threshold: float = 0.12):
        self.max_distance_km = max_distance_km
        self.decay_scale_km = decay_scale_km
        self.wind_weight = wind_weight
        self.spatial_weight = spatial_weight
        self.min_threshold = min_threshold

    def build_wind_advection_graph(self, stations_df: pd.DataFrame, wind_u: float, wind_v: float, wind_speed: float) -> tuple:
        """
        Builds a directed, wind-advection weighted adjacency matrix for a specific timestamp.
        
        Args:
            stations_df: DataFrame with ['station_id', 'lat', 'lon']
            wind_u: u-component of wind vector (m/s)
            wind_v: v-component of wind vector (m/s)
            wind_speed: overall wind speed (m/s)
            
        Returns:
            edge_index: torch.LongTensor of shape [2, num_edges]
            edge_attr: torch.FloatTensor of shape [num_edges, 1]
        """
        coords = stations_df[['lon', 'lat']].values
        num_nodes = len(stations_df)
        
        # Approximate distance in km using 111 km per degree lat/lon
        # (Accurate for Delhi ~28.6N where 1 deg lon ≈ 97.5km, 1 deg lat ≈ 110.8km)
        lat_scale = 111.0
        lon_scale = 111.0 * np.cos(np.radians(28.6))
        scaled_coords = coords * np.array([lon_scale, lat_scale])
        
        dist_matrix = cdist(scaled_coords, scaled_coords)
        
        # Wind direction vector (pointing to where the wind blows)
        wind_vec = np.array([wind_u, wind_v])
        wind_norm = np.linalg.norm(wind_vec)
        if wind_norm > 1e-4:
            wind_unit = wind_vec / wind_norm
        else:
            wind_unit = np.zeros(2)

        edge_list = []
        weight_list = []
        
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i == j:
                    continue
                
                d = dist_matrix[i, j]
                if d > self.max_distance_km:
                    continue
                
                # Displacement vector from node i (source) to node j (target)
                disp = scaled_coords[j] - scaled_coords[i]
                disp_norm = np.linalg.norm(disp)
                if disp_norm > 1e-4:
                    disp_unit = disp / disp_norm
                else:
                    disp_unit = np.zeros(2)
                
                # Spatial proximity weight (exponential decay)
                w_spatial = np.exp(-d / self.decay_scale_km)
                
                # Wind alignment: dot product between displacement and wind vector
                # Positive means node j is downstream of node i
                alignment = np.dot(disp_unit, wind_unit)
                # Scale advection strength with wind speed (normalized by moderate 5 m/s wind)
                advection_factor = max(0.0, alignment) * min(2.0, wind_speed / 5.0)
                
                w_total = (self.spatial_weight * w_spatial) + (self.wind_weight * advection_factor)
                
                if w_total >= self.min_threshold:
                    edge_list.append([i, j])
                    weight_list.append([w_total])
                    
        if not edge_list:
            # Fallback: nearest neighbors
            for i in range(num_nodes):
                nearest_j = np.argsort(dist_matrix[i])[1] # 0 is self
                edge_list.append([i, nearest_j])
                weight_list.append([0.5])
                
        edge_index = torch.tensor(edge_list, dtype=torch.long).t()
        edge_attr = torch.tensor(weight_list, dtype=torch.float)
        
        return edge_index, edge_attr