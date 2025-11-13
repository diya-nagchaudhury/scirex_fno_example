import torch
import torch.nn.functional as F
import numpy as np
from .config import FNOConfig, TrainingConfig, DataConfig
from .models import FNO1d
from .data import DataGenerator
from .training import Trainer
from .visualization import Visualizer


class FNOPipeline:
    """Complete pipeline for FNO training and evaluation"""
    
    def __init__(self, pde_type: str, 
                 fno_config: FNOConfig = None,
                 train_config: TrainingConfig = None,
                 data_config: DataConfig = None):
        
        self.pde_type = pde_type
        self.fno_config = fno_config or FNOConfig()
        self.train_config = train_config or TrainingConfig()
        self.data_config = data_config or DataConfig()
    
    def run(self):
        """Execute complete pipeline"""
        print(f"\n{'='*60}")
        print(f"Training FNO for {self.pde_type.upper()} equation")
        print(f"{'='*60}")
        
        # Generate data
        print("Generating training data...")
        n_total = self.data_config.n_train + self.data_config.n_test
        all_x, all_y = DataGenerator.generate_dataset(
            self.pde_type, n_total, self.data_config
        )
        
        # Split train/test
        train_x = all_x[:self.data_config.n_train]
        train_y = all_y[:self.data_config.n_train]
        test_x = all_x[self.data_config.n_train:]
        test_y = all_y[self.data_config.n_train:]
        
        print(f"Train data shape: input={train_x.shape}, output={train_y.shape}")
        print(f"Test data shape: input={test_x.shape}, output={test_y.shape}")
        print(f"Input range: [{train_x.min():.4f}, {train_x.max():.4f}]")
        print(f"Output range: [{train_y.min():.4f}, {train_y.max():.4f}]")
        
        # Create model
        model = FNO1d(self.fno_config)
        print(f"Model parameters: {model.count_parameters():,}")
        
        # Train
        print("Training...")
        trainer = Trainer(model, self.train_config)
        
        try:
            losses = trainer.train(train_x, train_y, test_x, test_y)
        except RuntimeError as e:
            print(f"Training failed: {e}")
            return
        
        # Final test evaluation
        model.eval()
        with torch.no_grad():
            test_pred = model(test_x)
            test_mse = F.mse_loss(test_pred, test_y).item()
            test_mae = F.l1_loss(test_pred, test_y).item()
        
        test_metrics = {'mse': test_mse, 'mae': test_mae}
        
        # Visualization on single example
        print("Generating visualization...")
        viz_x, viz_y = DataGenerator.generate_dataset(self.pde_type, 1, self.data_config)
        
        model.eval()
        with torch.no_grad():
            viz_pred = model(viz_x)
        
        viz_error = np.abs(viz_y[0].numpy() - viz_pred[0].numpy()).mean()
        
        # Plot and print results
        Visualizer.plot_results(self.pde_type, losses, 
                               (viz_x, viz_y, viz_pred), test_metrics)
        Visualizer.print_summary(self.pde_type, losses, test_metrics, 
                                viz_error, viz_y)
        print(f"  Figure saved as: fno_{self.pde_type}_results.png")