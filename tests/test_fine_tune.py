import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import numpy as np
import pandas as pd
import torch

from fine_tune import FineTune
from data_processor import DataProcessor, DataConfig


class TestFineTuneInit:
    """Test cases for FineTune initialization"""

    def test_default_init(self):
        """Test default initialization values"""
        ft = FineTune()
        assert ft.w_list == (12, 24, 36)
        assert ft.hidden_list == (32, 64, 128)
        assert ft.lr_list == (1e-3, 3e-4, 1e-4)
        assert ft.activations == ("linear", "sigmoid", "tanh", "relu")
        assert ft.batch_size == 512
        assert ft.max_epochs == 30

    def test_custom_w_list(self):
        """Test custom window list"""
        ft = FineTune(w_list=(6, 12, 18))
        assert ft.w_list == (6, 12, 18)

    def test_custom_hidden_list(self):
        """Test custom hidden dimensions list"""
        ft = FineTune(hidden_list=(16, 32))
        assert ft.hidden_list == (16, 32)

    def test_custom_lr_list(self):
        """Test custom learning rate list"""
        ft = FineTune(lr_list=(1e-2, 1e-3))
        assert ft.lr_list == (1e-2, 1e-3)

    def test_custom_activations(self):
        """Test custom activations list"""
        ft = FineTune(activations=("relu", "tanh"))
        assert ft.activations == ("relu", "tanh")

    def test_custom_batch_size(self):
        """Test custom batch size"""
        ft = FineTune(batch_size=256)
        assert ft.batch_size == 256

    def test_custom_max_epochs(self):
        """Test custom max epochs"""
        ft = FineTune(max_epochs=50)
        assert ft.max_epochs == 50

    def test_processor_attribute(self):
        """Test processor attribute is set to DataProcessor class"""
        ft = FineTune()
        assert ft.processor == DataProcessor


class TestFineTuneGridSearch:
    """Test cases for FineTune grid_search_mlp method"""

    @pytest.fixture
    def fine_tuner(self):
        """Fixture to provide a minimal FineTune instance for testing"""
        return FineTune(
            w_list=(3,),  # Small window for fast tests
            hidden_list=(8,),  # Small hidden dim
            lr_list=(1e-3,),  # Single learning rate
            activations=("relu",),  # Single activation
            batch_size=16,
            max_epochs=2,
        )

    @pytest.fixture
    def sample_data(self):
        """Fixture to provide sample data for grid search"""
        np.random.seed(42)
        n_samples = 100
        dates = pd.date_range("2006-01-31", periods=n_samples, freq="ME")

        df = pd.DataFrame({
            "PERMNO": [12345] * n_samples,
            "date": dates,
            "RETX": np.random.randn(n_samples) * 0.05,
            "vwretd": np.random.randn(n_samples) * 0.03,
            "split": ["train"] * 60 + ["val"] * 40,
        })
        return df

    @pytest.fixture
    def sample_data_with_ff(self):
        """Fixture to provide sample data with FF factors for grid search"""
        np.random.seed(42)
        n_samples = 100
        dates = pd.date_range("2006-01-31", periods=n_samples, freq="ME")

        df = pd.DataFrame({
            "PERMNO": [12345] * n_samples,
            "date": dates,
            "RETX": np.random.randn(n_samples) * 0.05,
            "vwretd": np.random.randn(n_samples) * 0.03,
            "split": ["train"] * 60 + ["val"] * 40,
            "Mkt-RF": np.random.randn(n_samples) * 0.02,
            "SMB": np.random.randn(n_samples) * 0.01,
            "HML": np.random.randn(n_samples) * 0.01,
            "RMW": np.random.randn(n_samples) * 0.01,
            "CMA": np.random.randn(n_samples) * 0.01,
            "rf": np.random.randn(n_samples) * 0.001,
        })
        return df

    def test_grid_search_returns_results_and_best(self, fine_tuner, sample_data):
        """Test grid_search_mlp returns results list and best dict"""
        results, best = fine_tuner.grid_search_mlp(sample_data, with_ff=False)

        assert isinstance(results, list)
        assert isinstance(best, dict)
        assert len(results) > 0

    def test_grid_search_results_structure(self, fine_tuner, sample_data):
        """Test grid_search_mlp results have correct structure"""
        results, best = fine_tuner.grid_search_mlp(sample_data, with_ff=False)

        for result in results:
            assert "w" in result
            assert "hidden" in result
            assert "lr" in result
            assert "activation" in result
            assert "val_loss" in result

    def test_grid_search_best_structure(self, fine_tuner, sample_data):
        """Test grid_search_mlp best dict has correct structure"""
        results, best = fine_tuner.grid_search_mlp(sample_data, with_ff=False)

        assert "val" in best
        assert "combo" in best
        assert "state" in best
        assert "in_dim" in best
        assert "history" in best

    def test_grid_search_best_combo_structure(self, fine_tuner, sample_data):
        """Test best combo has all hyperparameters"""
        results, best = fine_tuner.grid_search_mlp(sample_data, with_ff=False)

        combo = best["combo"]
        assert "w" in combo
        assert "hidden" in combo
        assert "lr" in combo
        assert "activation" in combo

    def test_grid_search_best_val_is_finite(self, fine_tuner, sample_data):
        """Test best validation loss is finite"""
        results, best = fine_tuner.grid_search_mlp(sample_data, with_ff=False)

        assert best["val"] < float("inf")
        assert best["val"] >= 0

    def test_grid_search_best_state_is_dict(self, fine_tuner, sample_data):
        """Test best state is a dict of tensors"""
        results, best = fine_tuner.grid_search_mlp(sample_data, with_ff=False)

        assert isinstance(best["state"], dict)
        for key, value in best["state"].items():
            assert isinstance(value, torch.Tensor)

    def test_grid_search_with_ff_true(self, fine_tuner, sample_data_with_ff):
        """Test grid_search_mlp with with_ff=True"""
        results, best = fine_tuner.grid_search_mlp(sample_data_with_ff, with_ff=True)

        # Should have more input dimensions with FF factors
        # w=3, so features = 3 (RETX lags) + 3*6 (FF factor lags) = 21
        assert best["in_dim"] == 21
        assert len(results) > 0

    def test_grid_search_with_ff_false(self, fine_tuner, sample_data):
        """Test grid_search_mlp with with_ff=False"""
        results, best = fine_tuner.grid_search_mlp(sample_data, with_ff=False)

        # w=3, so features = 3 (RETX lags only)
        assert best["in_dim"] == 3

    def test_grid_search_in_dim_differs_with_ff(self, fine_tuner, sample_data_with_ff):
        """Test that input dimension differs based on with_ff flag"""
        results_no_ff, best_no_ff = fine_tuner.grid_search_mlp(sample_data_with_ff, with_ff=False)
        results_with_ff, best_with_ff = fine_tuner.grid_search_mlp(sample_data_with_ff, with_ff=True)

        # With FF should have more features
        assert best_with_ff["in_dim"] > best_no_ff["in_dim"]

    def test_grid_search_history_structure(self, fine_tuner, sample_data):
        """Test best history has train, val, lr keys"""
        results, best = fine_tuner.grid_search_mlp(sample_data, with_ff=False)

        history = best["history"]
        assert "train" in history
        assert "val" in history
        assert "lr" in history


class TestFineTuneMultipleHyperparams:
    """Test FineTune with multiple hyperparameter combinations"""

    @pytest.fixture
    def multi_tuner(self):
        """Fixture for testing multiple hyperparameter combinations"""
        return FineTune(
            w_list=(3, 4),
            hidden_list=(8, 16),
            lr_list=(1e-3,),
            activations=("relu",),
            batch_size=16,
            max_epochs=2,
        )

    @pytest.fixture
    def sample_data(self):
        """Fixture to provide sample data"""
        np.random.seed(42)
        n_samples = 100
        dates = pd.date_range("2006-01-31", periods=n_samples, freq="ME")

        df = pd.DataFrame({
            "PERMNO": [12345] * n_samples,
            "date": dates,
            "RETX": np.random.randn(n_samples) * 0.05,
            "vwretd": np.random.randn(n_samples) * 0.03,
            "split": ["train"] * 60 + ["val"] * 40,
        })
        return df

    def test_grid_search_explores_all_combos(self, multi_tuner, sample_data):
        """Test grid search explores all hyperparameter combinations"""
        results, best = multi_tuner.grid_search_mlp(sample_data, with_ff=False)

        # 2 windows * 2 hidden dims * 1 lr * 1 activation = 4 combinations
        assert len(results) == 4

    def test_grid_search_best_is_minimum(self, multi_tuner, sample_data):
        """Test best result has minimum validation loss"""
        results, best = multi_tuner.grid_search_mlp(sample_data, with_ff=False)

        min_val_loss = min(r["val_loss"] for r in results)
        assert best["val"] == min_val_loss


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
