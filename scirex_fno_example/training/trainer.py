"""FNO trainer"""
import torch
import torch.nn.functional as F
from typing import Dict, List
from ..config import TrainingConfig
from ..models import FNO1d


class Trainer:
    """Trainer for FNO model"""
    
    def __init__(self, model: FNO1d, config: TrainingConfig):
        self.model = model
        self.config = config
        
        self.optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=config.learning_rate, 
            weight_decay=config.weight_decay
        )
        
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='min', 
            factor=config.lr_factor, 
            patience=config.lr_patience, 
         
        )
        
        self.train_losses = []
        self.test_losses = []
    
    def train_epoch(self, train_x: torch.Tensor, train_y: torch.Tensor) -> float:
        """Train for one epoch"""
        self.model.train()
        epoch_loss = 0
        n_batches = 0
        n_samples = train_x.shape[0]
        
        indices = torch.randperm(n_samples)
        for i in range(0, n_samples, self.config.batch_size):
            batch_idx = indices[i:i+self.config.batch_size]
            batch_x = train_x[batch_idx]
            batch_y = train_y[batch_idx]
            
            self.optimizer.zero_grad()
            pred = self.model(batch_x)
            loss = F.mse_loss(pred, batch_y)
            
            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"NaN/Inf detected in loss")
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 
                                          max_norm=self.config.grad_clip_norm)
            self.optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        return epoch_loss / n_batches
    
    def evaluate(self, test_x: torch.Tensor, test_y: torch.Tensor) -> float:
        """Evaluate on test set"""
        self.model.eval()
        with torch.no_grad():
            pred = self.model(test_x)
            loss = F.mse_loss(pred, test_y).item()
        return loss
    
    def train(self, train_x: torch.Tensor, train_y: torch.Tensor,
              test_x: torch.Tensor, test_y: torch.Tensor) -> Dict[str, List[float]]:
        """
        Full training loop
        
        Returns:
            Dictionary with 'train_losses' and 'test_losses'
        """
        for epoch in range(self.config.epochs):
            train_loss = self.train_epoch(train_x, train_y)
            test_loss = self.evaluate(test_x, test_y)
            
            self.train_losses.append(train_loss)
            self.test_losses.append(test_loss)
            
            self.scheduler.step(test_loss)
            
            if (epoch + 1) % 20 == 0:
                lr = self.optimizer.param_groups[0]['lr']
                print(f'Epoch {epoch+1}/{self.config.epochs}, '
                      f'Train Loss: {train_loss:.6f}, '
                      f'Test Loss: {test_loss:.6f}, '
                      f'LR: {lr:.6f}')
        
        return {
            'train_losses': self.train_losses,
            'test_losses': self.test_losses
        }