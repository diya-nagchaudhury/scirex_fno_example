"""FNO block module"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .spectral_conv import SpectralConv1d


class FNOBlock1d(nn.Module):
    """Single FNO block with spectral and local operations"""
    
    def __init__(self, width: int, modes: int):
        super().__init__()
        self.spectral_conv = SpectralConv1d(width, width, modes)
        self.linear = nn.Conv1d(width, width, 1)
        self.norm = nn.BatchNorm1d(width)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, width, nx)
        Returns:
            Output tensor of shape (batch, width, nx)
        """
        x1 = self.spectral_conv(x)
        x2 = self.linear(x)
        x = self.norm(x1 + x2)
        x = F.gelu(x)
        return x