"""Spectral convolution layer"""
import torch
import torch.nn as nn


class SpectralConv1d(nn.Module):
    """1D Fourier layer - performs convolution in Fourier space"""
    
    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        
        # Initialize with smaller scale for stability
        self.scale = (1 / (in_channels * out_channels)) ** 0.5
        self.weights = nn.Parameter(
            self.scale * torch.randn(in_channels, out_channels, self.modes, dtype=torch.cfloat)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, channels, nx)
        Returns:
            Output tensor of shape (batch, channels, nx)
        """
        batch = x.shape[0]
        
        # Compute FFT
        x_ft = torch.fft.rfft(x, dim=-1, norm='ortho')
        
        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batch, self.out_channels, x_ft.size(-1), 
                            device=x.device, dtype=torch.cfloat)
        
        modes = min(self.modes, x_ft.size(-1))
        out_ft[:, :, :modes] = torch.einsum(
            "bix,iox->box",
            x_ft[:, :, :modes],
            self.weights[:, :, :modes]
        )
        
        # Return to physical space
        x = torch.fft.irfft(out_ft, n=x.size(-1), dim=-1, norm='ortho')
        return x