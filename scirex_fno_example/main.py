"""Main entry point for FNO experiments"""
import torch
import numpy as np
from scirex_fno_example.pipeline import FNOPipeline
from scirex_fno_example.config import FNOConfig, TrainingConfig, DataConfig


def main():
    """Run FNO experiments for all PDEs"""
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run experiments for all PDEs
    for pde in ['wave', 'heat', 'advection']:
        pipeline = FNOPipeline(pde)
        pipeline.run()
        print()


def main_custom_config():
    """Run FNO with custom configuration"""
    # Custom configurations
    fno_config = FNOConfig(
        modes=16,
        width=64,
        n_layers=6,
        in_channels=2,
        out_channels=1
    )
    
    train_config = TrainingConfig(
        epochs=300,
        learning_rate=1e-3,
        batch_size=32
    )
    
    data_config = DataConfig(
        nx=512,
        n_train=500,
        n_test=100
    )
    
    # Run with custom config
    pipeline = FNOPipeline(
        pde_type='advection',
        fno_config=fno_config,
        train_config=train_config,
        data_config=data_config
    )
    pipeline.run()


if __name__ == "__main__":
    # Run default configuration
    main()