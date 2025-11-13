import torch
import torch.nn as nn
import torch.nn.functional as F
from ..config import FNOConfig
from .fno_block import FNOBlock1d


class FNO1d(nn.Module):
    """Full FNO network for operator learning"""
    
    def __init__(self, config: FNOConfig):
        super().__init__()
        self.config = config
        
        # Lift to higher dimension
        self.fc0 = nn.Linear(config.in_channels, config.width)
        
        # FNO blocks
        self.blocks = nn.ModuleList([
            FNOBlock1d(config.width, config.modes) 
            for _ in range(config.n_layers)
        ])
        
        # Project back to solution
        self.fc1 = nn.Linear(config.width, 128)
        self.fc2 = nn.Linear(128, config.out_channels)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, nx, in_channels)
        Returns:
            Output tensor of shape (batch, nx)
        """
        # Lift
        x = self.fc0(x)
        
        # Transpose for conv
        x = x.permute(0, 2, 1)
        
        # FNO blocks
        for block in self.blocks:
            x = block(x)
        
        # Transpose back
        x = x.permute(0, 2, 1)
        
        # Project to output
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        
        return x.squeeze(-1)
    
    def count_parameters(self) -> int:
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.parameters())