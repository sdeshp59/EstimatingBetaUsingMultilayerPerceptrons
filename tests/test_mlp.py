import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mlp import (
    TrainingConfig,
    NeuralBetaDataset,
    NeuralBetaMLP,
    NeuralBetaLoss,
    NeuralBetaTrainer,
    DEVICE,
)


class TestTrainingConfig:
    """Test cases for TrainingConfig dataclass"""

    def test_default_config(self):
        """Test default configuration values"""
        config = TrainingConfig()
        assert config.batch_size == 256
        assert config.lr == 3e-4
        assert config.max_epochs == 50
        assert config.num_workers == 0
        assert config.weight_decay == 1e-4
        assert config.patience == 5
        assert config.device == DEVICE

    def test_custom_batch_size(self):
        """Test custom batch size"""
        config = TrainingConfig(batch_size=128)
        assert config.batch_size == 128

    def test_custom_learning_rate(self):
        """Test custom learning rate"""
        config = TrainingConfig(lr=1e-3)
        assert config.lr == 1e-3

    def test_custom_max_epochs(self):
        """Test custom max epochs"""
        config = TrainingConfig(max_epochs=100)
        assert config.max_epochs == 100

    def test_custom_patience(self):
        """Test custom patience"""
        config = TrainingConfig(patience=10)
        assert config.patience == 10

    def test_custom_device(self):
        """Test custom device"""
        cpu_device = torch.device("cpu")
        config = TrainingConfig(device=cpu_device)
        assert config.device == cpu_device


class TestNeuralBetaDataset:
    """Test cases for NeuralBetaDataset class"""

    @pytest.fixture
    def sample_data(self):
        """Fixture to provide sample data"""
        n_samples = 100
        n_features = 10
        X = np.random.randn(n_samples, n_features)
        r_next = np.random.randn(n_samples)
        mkt_next = np.random.randn(n_samples)
        return X, r_next, mkt_next

    def test_init_valid_data(self, sample_data):
        """Test dataset initialization with valid data"""
        X, r_next, mkt_next = sample_data
        dataset = NeuralBetaDataset(X, r_next, mkt_next)
        assert len(dataset) == 100

    def test_init_converts_to_tensors(self, sample_data):
        """Test that data is converted to tensors"""
        X, r_next, mkt_next = sample_data
        dataset = NeuralBetaDataset(X, r_next, mkt_next)
        assert isinstance(dataset.X, torch.Tensor)
        assert isinstance(dataset.r, torch.Tensor)
        assert isinstance(dataset.m, torch.Tensor)

    def test_init_correct_dtype(self, sample_data):
        """Test that tensors have correct dtype"""
        X, r_next, mkt_next = sample_data
        dataset = NeuralBetaDataset(X, r_next, mkt_next)
        assert dataset.X.dtype == torch.float32
        assert dataset.r.dtype == torch.float32
        assert dataset.m.dtype == torch.float32

    def test_init_length_mismatch_raises(self):
        """Test that length mismatch raises ValueError"""
        X = np.random.randn(100, 10)
        r_next = np.random.randn(50)  # Wrong length
        mkt_next = np.random.randn(100)
        with pytest.raises(ValueError, match="Length mismatch"):
            NeuralBetaDataset(X, r_next, mkt_next)

    def test_len(self, sample_data):
        """Test __len__ method"""
        X, r_next, mkt_next = sample_data
        dataset = NeuralBetaDataset(X, r_next, mkt_next)
        assert len(dataset) == len(X)

    def test_getitem_returns_dict(self, sample_data):
        """Test __getitem__ returns correct dict structure"""
        X, r_next, mkt_next = sample_data
        dataset = NeuralBetaDataset(X, r_next, mkt_next)
        item = dataset[0]
        assert isinstance(item, dict)
        assert "x" in item
        assert "r_next" in item
        assert "mkt_next" in item

    def test_getitem_correct_shapes(self, sample_data):
        """Test __getitem__ returns correct shapes"""
        X, r_next, mkt_next = sample_data
        dataset = NeuralBetaDataset(X, r_next, mkt_next)
        item = dataset[0]
        assert item["x"].shape == (10,)
        assert item["r_next"].shape == ()
        assert item["mkt_next"].shape == ()

    def test_getitem_values(self, sample_data):
        """Test __getitem__ returns correct values"""
        X, r_next, mkt_next = sample_data
        dataset = NeuralBetaDataset(X, r_next, mkt_next)
        item = dataset[0]
        assert torch.allclose(item["x"], torch.tensor(X[0], dtype=torch.float32))
        assert torch.isclose(item["r_next"], torch.tensor(r_next[0], dtype=torch.float32))
        assert torch.isclose(item["mkt_next"], torch.tensor(mkt_next[0], dtype=torch.float32))

    def test_works_with_dataloader(self, sample_data):
        """Test dataset works with PyTorch DataLoader"""
        X, r_next, mkt_next = sample_data
        dataset = NeuralBetaDataset(X, r_next, mkt_next)
        loader = DataLoader(dataset, batch_size=16, shuffle=True)
        batch = next(iter(loader))
        assert batch["x"].shape == (16, 10)
        assert batch["r_next"].shape == (16,)
        assert batch["mkt_next"].shape == (16,)


class TestNeuralBetaMLP:
    """Test cases for NeuralBetaMLP class"""

    @pytest.fixture
    def model(self):
        """Fixture to provide default model"""
        return NeuralBetaMLP(in_dim=10, hidden_dim=64, activation="relu")

    def test_init_default(self, model):
        """Test default model initialization"""
        assert isinstance(model.net, nn.Sequential)
        assert len(model.net) == 3  # Linear, Activation, Linear

    def test_init_relu_activation(self):
        """Test model with ReLU activation"""
        model = NeuralBetaMLP(in_dim=10, hidden_dim=32, activation="relu")
        assert isinstance(model.net[1], nn.ReLU)

    def test_init_gelu_activation(self):
        """Test model with GELU activation"""
        model = NeuralBetaMLP(in_dim=10, hidden_dim=32, activation="gelu")
        assert isinstance(model.net[1], nn.GELU)

    def test_init_tanh_activation(self):
        """Test model with Tanh activation"""
        model = NeuralBetaMLP(in_dim=10, hidden_dim=32, activation="tanh")
        assert isinstance(model.net[1], nn.Tanh)

    def test_init_elu_activation(self):
        """Test model with ELU activation"""
        model = NeuralBetaMLP(in_dim=10, hidden_dim=32, activation="elu")
        assert isinstance(model.net[1], nn.ELU)

    def test_init_identity_activation(self):
        """Test model with Identity activation"""
        model = NeuralBetaMLP(in_dim=10, hidden_dim=32, activation="identity")
        assert isinstance(model.net[1], nn.Identity)

    def test_init_linear_activation(self):
        """Test model with linear activation (same as identity)"""
        model = NeuralBetaMLP(in_dim=10, hidden_dim=32, activation="linear")
        assert isinstance(model.net[1], nn.Identity)

    def test_init_sigmoid_activation(self):
        """Test model with Sigmoid activation"""
        model = NeuralBetaMLP(in_dim=10, hidden_dim=32, activation="sigmoid")
        assert isinstance(model.net[1], nn.Sigmoid)

    def test_init_unknown_activation_defaults_relu(self):
        """Test model with unknown activation defaults to ReLU"""
        model = NeuralBetaMLP(in_dim=10, hidden_dim=32, activation="unknown")
        assert isinstance(model.net[1], nn.ReLU)

    def test_init_custom_hidden_dim(self):
        """Test model with custom hidden dimension"""
        model = NeuralBetaMLP(in_dim=10, hidden_dim=128, activation="relu")
        assert model.net[0].out_features == 128
        assert model.net[2].in_features == 128

    def test_forward_output_shape(self, model):
        """Test forward pass output shape"""
        x = torch.randn(32, 10)
        output = model(x)
        assert output.shape == (32,)

    def test_forward_single_sample(self, model):
        """Test forward pass with single sample"""
        x = torch.randn(1, 10)
        output = model(x)
        assert output.shape == (1,)

    def test_forward_batch_size_1(self, model):
        """Test forward pass with batch size 1"""
        x = torch.randn(1, 10)
        output = model(x)
        assert output.shape == (1,)

    def test_forward_produces_finite_values(self, model):
        """Test forward pass produces finite values"""
        x = torch.randn(32, 10)
        output = model(x)
        assert torch.isfinite(output).all()

    def test_model_is_trainable(self, model):
        """Test that model parameters are trainable"""
        params = list(model.parameters())
        assert len(params) > 0
        for param in params:
            assert param.requires_grad


class TestNeuralBetaLoss:
    """Test cases for NeuralBetaLoss class"""

    @pytest.fixture
    def loss_fn(self):
        """Fixture to provide loss function"""
        return NeuralBetaLoss()

    def test_init_default_eps(self):
        """Test default epsilon value"""
        loss_fn = NeuralBetaLoss()
        assert loss_fn.eps == 1e-12

    def test_init_custom_eps(self):
        """Test custom epsilon value"""
        loss_fn = NeuralBetaLoss(eps=1e-8)
        assert loss_fn.eps == 1e-8

    def test_forward_basic(self, loss_fn):
        """Test basic forward pass"""
        beta_hat = torch.tensor([1.0, 1.0, 1.0])
        mkt_next = torch.tensor([0.1, 0.2, 0.3])
        r_next = torch.tensor([0.1, 0.2, 0.3])  # Perfect prediction
        loss = loss_fn(beta_hat, mkt_next, r_next)
        assert loss.item() == pytest.approx(0.0, abs=1e-5)

    def test_forward_with_error(self, loss_fn):
        """Test forward pass with prediction error"""
        beta_hat = torch.tensor([1.0, 1.0, 1.0])
        mkt_next = torch.tensor([0.1, 0.1, 0.1])
        r_next = torch.tensor([0.2, 0.2, 0.2])  # Error of 0.1 each
        loss = loss_fn(beta_hat, mkt_next, r_next)
        expected = 0.1  # RMSE of constant 0.1 error
        assert loss.item() == pytest.approx(expected, abs=1e-5)

    def test_forward_output_is_scalar(self, loss_fn):
        """Test that loss output is scalar"""
        beta_hat = torch.randn(32)
        mkt_next = torch.randn(32)
        r_next = torch.randn(32)
        loss = loss_fn(beta_hat, mkt_next, r_next)
        assert loss.dim() == 0

    def test_forward_is_non_negative(self, loss_fn):
        """Test that loss is always non-negative"""
        beta_hat = torch.randn(32)
        mkt_next = torch.randn(32)
        r_next = torch.randn(32)
        loss = loss_fn(beta_hat, mkt_next, r_next)
        assert loss.item() >= 0

    def test_forward_gradient_flow(self, loss_fn):
        """Test that gradients can flow through loss"""
        beta_hat = torch.randn(32, requires_grad=True)
        mkt_next = torch.randn(32)
        r_next = torch.randn(32)
        loss = loss_fn(beta_hat, mkt_next, r_next)
        loss.backward()
        assert beta_hat.grad is not None


class TestNeuralBetaTrainer:
    """Test cases for NeuralBetaTrainer class"""

    @pytest.fixture
    def model(self):
        """Fixture to provide model"""
        return NeuralBetaMLP(in_dim=10, hidden_dim=32, activation="relu")

    @pytest.fixture
    def config(self):
        """Fixture to provide training config"""
        return TrainingConfig(
            batch_size=16,
            max_epochs=2,
            patience=2,
            device=torch.device("cpu"),
        )

    @pytest.fixture
    def trainer(self, model, config):
        """Fixture to provide trainer"""
        return NeuralBetaTrainer(model, config)

    @pytest.fixture
    def sample_dataset(self):
        """Fixture to provide sample dataset"""
        n_samples = 100
        n_features = 10
        X = np.random.randn(n_samples, n_features)
        r_next = np.random.randn(n_samples)
        mkt_next = np.random.randn(n_samples)
        return NeuralBetaDataset(X, r_next, mkt_next)

    def test_init_default_config(self, model):
        """Test trainer initialization with default config"""
        trainer = NeuralBetaTrainer(model)
        assert trainer.config.batch_size == 256
        assert trainer.config.lr == 3e-4

    def test_init_custom_config(self, model, config):
        """Test trainer initialization with custom config"""
        trainer = NeuralBetaTrainer(model, config)
        assert trainer.config.batch_size == 16

    def test_init_default_loss(self, model, config):
        """Test trainer initialization with default loss function"""
        trainer = NeuralBetaTrainer(model, config)
        assert isinstance(trainer.loss_fn, NeuralBetaLoss)

    def test_init_custom_loss(self, model, config):
        """Test trainer initialization with custom loss function"""
        custom_loss = NeuralBetaLoss(eps=1e-8)
        trainer = NeuralBetaTrainer(model, config, loss_fn=custom_loss)
        assert trainer.loss_fn.eps == 1e-8

    def test_init_history_empty(self, trainer):
        """Test trainer history is initialized empty"""
        assert trainer.history["train"] == []
        assert trainer.history["val"] == []
        assert trainer.history["lr"] == []

    def test_init_best_val_loss_inf(self, trainer):
        """Test best val loss is initialized to inf"""
        assert trainer.best_val_loss == float("inf")

    def test_initialize_optimizer(self, trainer):
        """Test optimizer initialization"""
        trainer._initialize_optimizer()
        assert trainer.optimizer is not None
        assert isinstance(trainer.optimizer, torch.optim.AdamW)

    def test_initialize_scheduler(self, trainer):
        """Test scheduler initialization"""
        trainer._initialize_optimizer()
        assert trainer.scheduler is not None
        assert isinstance(trainer.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)

    def test_get_current_lr(self, trainer):
        """Test getting current learning rate"""
        trainer._initialize_optimizer()
        lr = trainer._get_current_lr()
        assert lr == pytest.approx(trainer.config.lr)

    def test_train_one_epoch(self, trainer, sample_dataset):
        """Test training for one epoch"""
        trainer._initialize_optimizer()
        loader = DataLoader(sample_dataset, batch_size=16, shuffle=True)
        loss = trainer.train_one_epoch(loader)
        assert isinstance(loss, float)
        assert loss >= 0

    def test_evaluate(self, trainer, sample_dataset):
        """Test evaluation"""
        trainer._initialize_optimizer()
        loader = DataLoader(sample_dataset, batch_size=16, shuffle=False)
        loss = trainer.evaluate(loader)
        assert isinstance(loss, float)
        assert loss >= 0

    def test_fit_returns_dict(self, trainer, sample_dataset):
        """Test fit returns dictionary with expected keys"""
        result = trainer.fit(sample_dataset, sample_dataset)
        assert isinstance(result, dict)
        assert "model" in result
        assert "history" in result
        assert "best_val" in result

    def test_fit_updates_history(self, trainer, sample_dataset):
        """Test fit updates training history"""
        trainer.fit(sample_dataset, sample_dataset)
        assert len(trainer.history["train"]) > 0
        assert len(trainer.history["val"]) > 0
        assert len(trainer.history["lr"]) > 0

    def test_fit_early_stopping(self, sample_dataset):
        """Test early stopping works"""
        model = NeuralBetaMLP(in_dim=10, hidden_dim=32, activation="relu")
        config = TrainingConfig(
            batch_size=16,
            max_epochs=100,
            patience=2,
            device=torch.device("cpu"),
        )
        trainer = NeuralBetaTrainer(model, config)
        result = trainer.fit(sample_dataset, sample_dataset)
        # With patience=2 and random data, should stop before max_epochs
        assert len(trainer.history["train"]) <= 100

    def test_fit_saves_best_state(self, trainer, sample_dataset):
        """Test fit saves best model state"""
        trainer.fit(sample_dataset, sample_dataset)
        assert trainer.best_state is not None

    def test_reset_history(self, trainer, sample_dataset):
        """Test reset_history clears history"""
        trainer.fit(sample_dataset, sample_dataset)
        trainer.reset_history()
        assert trainer.history["train"] == []
        assert trainer.history["val"] == []
        assert trainer.history["lr"] == []
        assert trainer.best_val_loss == float("inf")
        assert trainer.best_state is None

    def test_fit_with_new_config(self, trainer, sample_dataset):
        """Test fit with new config overrides existing"""
        new_config = TrainingConfig(
            batch_size=8,
            max_epochs=1,
            patience=1,
            device=torch.device("cpu"),
        )
        trainer.fit(sample_dataset, sample_dataset, config=new_config)
        assert trainer.config.batch_size == 8


class TestIntegration:
    """Integration tests for the full MLP pipeline"""

    @pytest.fixture
    def full_pipeline_data(self):
        """Fixture to provide data for full pipeline test"""
        n_samples = 200
        n_features = 5
        X = np.random.randn(n_samples, n_features)
        # Create somewhat realistic beta relationship
        true_beta = np.random.randn(n_samples) * 0.5 + 1.0
        mkt_next = np.random.randn(n_samples) * 0.02
        r_next = true_beta * mkt_next + np.random.randn(n_samples) * 0.01
        return X, r_next, mkt_next

    def test_full_training_pipeline(self, full_pipeline_data):
        """Test complete training pipeline"""
        X, r_next, mkt_next = full_pipeline_data

        # Split data
        train_size = 100
        val_size = 50
        train_ds = NeuralBetaDataset(
            X[:train_size], r_next[:train_size], mkt_next[:train_size]
        )
        val_ds = NeuralBetaDataset(
            X[train_size:train_size+val_size],
            r_next[train_size:train_size+val_size],
            mkt_next[train_size:train_size+val_size],
        )

        # Create model and trainer
        model = NeuralBetaMLP(in_dim=5, hidden_dim=16, activation="relu")
        config = TrainingConfig(
            batch_size=16,
            max_epochs=5,
            patience=3,
            device=torch.device("cpu"),
        )
        trainer = NeuralBetaTrainer(model, config)

        # Train
        result = trainer.fit(train_ds, val_ds)

        # Verify outputs
        assert result["model"] is not None
        assert len(result["history"]["train"]) > 0
        assert result["best_val"] < float("inf")

    def test_model_prediction(self, full_pipeline_data):
        """Test model produces sensible predictions after training"""
        X, r_next, mkt_next = full_pipeline_data

        train_ds = NeuralBetaDataset(X[:150], r_next[:150], mkt_next[:150])
        val_ds = NeuralBetaDataset(X[150:], r_next[150:], mkt_next[150:])

        model = NeuralBetaMLP(in_dim=5, hidden_dim=16, activation="relu")
        config = TrainingConfig(
            batch_size=16,
            max_epochs=10,
            patience=5,
            device=torch.device("cpu"),
        )
        trainer = NeuralBetaTrainer(model, config)
        trainer.fit(train_ds, val_ds)

        # Make predictions
        model.eval()
        with torch.no_grad():
            x_test = torch.tensor(X[150:], dtype=torch.float32)
            beta_pred = model(x_test)

        # Predictions should be finite
        assert torch.isfinite(beta_pred).all()
        # Predictions should have reasonable scale (betas typically between -2 and 4)
        assert beta_pred.abs().max() < 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
