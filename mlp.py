from dataclasses import dataclass, field
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random
import re
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import Callable, Dict, List, Tuple, Optional
import warnings

SEED = 20030910
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@dataclass
class TrainingConfig:
    """Configuration for training hyperparameters."""
    batch_size: int = 256
    lr: float = 3e-4
    max_epochs: int = 50
    num_workers: int = 0
    weight_decay: float = 1e-4
    patience: int = 5
    device: torch.device = field(default_factory=lambda: DEVICE)

class NeuralBetaDataset(Dataset):
    """
    Custom dataset that returns:
        x         -> feature vector at time t (shape [D])
        r_next    -> R_{i,t+1}
        mkt_next  -> MKT_{t+1}
    """
    def __init__(self, X, r_next, mkt_next):
        self.X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        self.r = torch.as_tensor(np.asarray(r_next), dtype=torch.float32).view(-1)
        self.m = torch.as_tensor(np.asarray(mkt_next), dtype=torch.float32).view(-1)
        if len(self.X) != len(self.r) or len(self.X) != len(self.m):
            raise ValueError("Length mismatch among X, r_next, mkt_next")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return {"x": self.X[idx], "r_next": self.r[idx], "mkt_next": self.m[idx]}
    
class NeuralBetaMLP(nn.Module):
    """Minimal NN for beta_hat prediction."""
    def __init__(self, in_dim, hidden_dim=64, activation="relu"):
        super().__init__()
        acts = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "tanh": nn.Tanh(),
            "elu": nn.ELU(),
            "identity": nn.Identity(),
            "linear": nn.Identity(),
            "sigmoid": nn.Sigmoid(),
        }
        act = acts.get(activation, nn.ReLU())
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            act,
            nn.Linear(hidden_dim, 1)  
        )
    def forward(self, x):
        beta_hat = self.net(x)
        return beta_hat.squeeze(-1)

class NeuralBetaLoss(nn.Module):
    """Loss = RMSE( R_{i,t+1}, beta_hat * MKT_{t+1} )"""
    def __init__(self, eps: float = 1e-12):
        super().__init__()
        self.eps = eps

    def forward(self, beta_hat: torch.Tensor, mkt_next: torch.Tensor, r_next: torch.Tensor) -> torch.Tensor:
        y_hat = beta_hat * mkt_next
        mse = torch.mean((r_next - y_hat) ** 2)
        return torch.sqrt(mse + self.eps)

class NeuralBetaTrainer:
    """Trainer class for Neural Beta models."""

    def __init__(self, model: nn.Module, config: Optional[TrainingConfig] = None, loss_fn: Optional[nn.Module] = None):
        self.model = model
        self.config = config if config is not None else TrainingConfig()
        self.loss_fn = loss_fn if loss_fn is not None else NeuralBetaLoss()
        self.device = self.config.device
        self.model.to(self.device)

        self.optimizer = None
        self.scheduler = None
        self.history = {"train": [], "val": [], "lr": []}
        self.best_val_loss = float("inf")
        self.best_state = None

    def _initialize_optimizer(self):
        """Initialize optimizer and learning rate scheduler."""
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=2
        )

    def _get_current_lr(self) -> float:
        """Get current learning rate from optimizer."""
        return self.optimizer.param_groups[0]["lr"] # type: ignore

    def train_one_epoch(self, loader: DataLoader) -> float:
        """Train model for one epoch."""
        self.model.train()
        running_loss, n_batches = 0.0, 0

        for batch in loader:
            x = batch["x"].to(self.device)
            r = batch["r_next"].to(self.device)
            m = batch["mkt_next"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True) # type: ignore
            beta_hat = self.model(x)
            loss = self.loss_fn(beta_hat, m, r)
            loss.backward()
            self.optimizer.step() # type: ignore

            running_loss += loss.item()
            n_batches += 1

        return running_loss / max(n_batches, 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> float:
        """Evaluate model on a dataset."""
        self.model.eval()
        running_loss, n_batches = 0.0, 0

        for batch in loader:
            x = batch["x"].to(self.device)
            r = batch["r_next"].to(self.device)
            m = batch["mkt_next"].to(self.device)

            beta_hat = self.model(x)
            loss = self.loss_fn(beta_hat, m, r)

            running_loss += loss.item()
            n_batches += 1

        return running_loss / max(n_batches, 1)

    def fit(self, train_ds: Dataset, val_ds: Dataset, config: Optional[TrainingConfig] = None) -> Dict:
        if config is not None:
            self.config = config
            self.device = config.device
            self.model.to(self.device)

        self._initialize_optimizer()

        train_loader = DataLoader(
            train_ds,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=(self.device.type == "cuda")
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=(self.device.type == "cuda")
        )

        bad_epochs = 0
        for epoch in range(1, self.config.max_epochs + 1):
            train_loss = self.train_one_epoch(train_loader)
            val_loss = self.evaluate(val_loader)

            self.scheduler.step(val_loss) # type: ignore

            self.history["train"].append(train_loss)
            self.history["val"].append(val_loss)
            self.history["lr"].append(self._get_current_lr())

            if val_loss < self.best_val_loss - 1e-6:
                self.best_val_loss = val_loss
                self.best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.config.patience:
                    break

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

        return {
            "model": self.model,
            "history": self.history,
            "best_val": self.best_val_loss
        }

    def reset_history(self):
        """Reset training history."""
        self.history = {"train": [], "val": [], "lr": []}
        self.best_val_loss = float("inf")
        self.best_state = None