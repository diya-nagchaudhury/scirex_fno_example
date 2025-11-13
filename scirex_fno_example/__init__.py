"""
FNO Package for PDE Operator Learning

A modular implementation of Fourier Neural Operators for learning
PDE solution operators.
"""

from .config import FNOConfig, TrainingConfig, DataConfig
from .models import FNO1d
from .solvers import WaveSolver, HeatSolver, AdvectionSolver
from .data import DataGenerator
from .training import Trainer
from .visualization import Visualizer
from .pipeline import FNOPipeline

__version__ = '1.0.0'

__all__ = [
    'FNOConfig',
    'TrainingConfig', 
    'DataConfig',
    'FNO1d',
    'WaveSolver',
    'HeatSolver',
    'AdvectionSolver',
    'DataGenerator',
    'Trainer',
    'Visualizer',
    'FNOPipeline',
]