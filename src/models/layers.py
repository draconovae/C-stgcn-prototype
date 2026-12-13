"""
Spatiotemporal Graph Convolutional Layers.
Fuses wind-advection graph message-passing with temporal GRU memory.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatioTemporalConvLayer(nn.Module):
    """
    Custom Spatiotemporal Graph Convolution Layer.
    Combines directed spatial message passing with temporal recurrence.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Spatial transformation layers: source and target fusion
        self.spatial_lin = nn.Linear(in_channels * 2, out_channels)
        
        # Temporal recurrence: GRU update cell
        self.temporal_cell = nn.GRUCell(out_channels, out_channels)
        
        # Normalization and dropout
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Node features [N, in_channels]
            edge_index: Graph directed edges [2, E]
            edge_weight: Advection edge weights [E, 1]
            h_prev: Previous hidden state [N, out_channels]
            
        Returns:
            h_next: Updated node hidden representations [N, out_channels]
        """
        N = x.size(0)
        row, col = edge_index
        
        # Extract features of source nodes
        x_src = x[row]
        
        # Message passing: weight source features by wind-advection weights
        msg = x_src * edge_weight
        
        # Aggregate messages into target nodes (col)
        agg_msg = torch.zeros(N, x.size(1), device=x.device, dtype=x.dtype)
        agg_msg.index_add_(0, col, msg)
        
        # Concatenate self node features with aggregated wind-advection messages
        combined = torch.cat([x, agg_msg], dim=-1)
        spatial_features = F.relu(self.spatial_lin(combined))
        spatial_features = self.dropout(spatial_features)
        
        # Recurrent temporal step
        h_next = self.temporal_cell(spatial_features, h_prev)
        h_next = self.norm(h_next)
        
        return h_next