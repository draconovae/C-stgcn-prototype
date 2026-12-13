"""
Utility Helper Functions.
Handles YAML configuration loading and PyTorch Geometric data sequence generation.
"""

import yaml
import torch
import pandas as pd
import numpy as np
from typing import Dict, List
from src.processing.graph_builder import DynamicGraphBuilder

def load_yaml_config(config_path: str) -> dict:
    """Loads and returns the YAML project configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def prepare_pyg_data_sequence(aligned_df: pd.DataFrame, stations_df: pd.DataFrame,
                             graph_builder: DynamicGraphBuilder) -> List[Dict]:
    """
    Transforms aligned hourly multi-station dataframe into sequential PyTorch Geometric graph dictionaries.
    
    Returns:
        List of dictionaries containing:
          - 'timestamp': pd.Timestamp
          - 'x': torch.Tensor [N, num_features]
          - 'edge_index': torch.Tensor [2, E]
          - 'edge_attr': torch.Tensor [E, 1]
          - 'y': torch.Tensor [N, 1]
          - 'station_ids': List[str]
    """
    # Sort by time then station
    aligned_df = aligned_df.sort_values(by=['timestamp', 'station_id']).reset_index(drop=True)
    timestamps = sorted(aligned_df['timestamp'].unique())
    num_nodes = len(stations_df)
    
    # Feature columns:
    # [pm25, traffic_proxy, industrial_proxy, wind_u_norm, wind_v_norm, pblh, temp]
    data_sequence = []
    
    for t in timestamps:
        t_df = aligned_df[aligned_df['timestamp'] == t].sort_values(by='station_id').reset_index(drop=True)
        if len(t_df) != num_nodes:
            continue
            
        # Node features
        x_vals = t_df[[
            'pm25', 'traffic_proxy', 'industrial_proxy',
            'wind_u_norm', 'wind_v_norm', 'pblh', 'temp'
        ]].values.astype(np.float32)
        
        y_vals = t_df[['pm25']].values.astype(np.float32)
        
        # Extract wind factors for graph building
        wind_u = float(t_df['wind_u'].iloc[0])
        wind_v = float(t_df['wind_v'].iloc[0])
        wind_speed = float(t_df['wind_speed'].iloc[0])
        
        edge_index, edge_attr = graph_builder.build_wind_advection_graph(
            stations_df, wind_u, wind_v, wind_speed
        )
        
        data_sequence.append({
            "timestamp": t,
            "x": torch.tensor(x_vals, dtype=torch.float32),
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "y": torch.tensor(y_vals, dtype=torch.float32),
            "station_ids": t_df['station_id'].tolist()
        })
        
    return data_sequence