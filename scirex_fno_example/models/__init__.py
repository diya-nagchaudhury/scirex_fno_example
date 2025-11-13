"""FNO model components"""
from .fno import FNO1d
from .fno_block import FNOBlock1d
from .spectral_conv import SpectralConv1d

__all__ = ['FNO1d', 'FNOBlock1d', 'SpectralConv1d']