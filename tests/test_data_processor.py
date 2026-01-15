import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import pandas as pd
import numpy as np
from datetime import datetime
from data_processor import DataProcessor, DataConfig


class TestDataConfig:
    """Test cases for DataConfig dataclass"""

    def test_default_config(self):
        """Test default configuration values"""
        config = DataConfig()
        assert config.date_col == "date"
        assert "PERMNO" in config.dtypes
        assert config.dtypes["PERMNO"] == "int64"

    def test_custom_date_col(self):
        """Test custom date column name"""
        config = DataConfig(date_col="custom_date")
        assert config.date_col == "custom_date"


class TestDataProcessor:
    """Test cases for DataProcessor class"""

    @pytest.fixture
    def config(self):
        """Fixture to provide DataConfig instance"""
        return DataConfig()

    @pytest.fixture
    def processor(self, config):
        """Fixture to provide DataProcessor instance"""
        return DataProcessor(config)

    @pytest.fixture
    def sample_crsp_data(self):
        """Fixture to provide sample CRSP data"""
        return pd.DataFrame({
            "date": pd.to_datetime(["2010-01-31", "2010-02-28", "2010-03-31"]),
            "PERMNO": [12345, 12345, 12345],
            "RET": ["0.05", "B", "-0.02"],
            "RETX": ["0.04", "0.01", "-0.01"],
            "SICCD": ["3711", "3711", "3711"],
            "vwretd": [0.03, 0.02, -0.01],
        })

    @pytest.fixture
    def sample_ff_data(self):
        """Fixture to provide sample Fama-French data"""
        return pd.DataFrame({
            "Unnamed: 0": ["201001", "201002", "201003", "Annual", ""],
            "Mkt-RF": ["2.5", "1.8", "-0.5", "10.0", ""],
            "SMB": ["0.5", "0.3", "-0.2", "5.0", ""],
            "HML": ["0.8", "0.6", "-0.3", "6.0", ""],
            "RMW": ["0.4", "0.2", "-0.1", "3.0", ""],
            "CMA": ["0.3", "0.1", "-0.2", "2.0", ""],
            "RF": ["0.1", "0.1", "0.05", "1.0", ""],
        })

    # Static method tests

    def test_clean_numeric_valid_number(self, processor):
        """Test _clean_numeric with valid numeric string"""
        result = processor._clean_numeric("0.05")
        assert result == 0.05

    def test_clean_numeric_with_letters(self, processor):
        """Test _clean_numeric with letter in string"""
        result = processor._clean_numeric("B")
        assert pd.isna(result)

    def test_clean_numeric_negative(self, processor):
        """Test _clean_numeric with negative number"""
        result = processor._clean_numeric("-0.02")
        assert result == -0.02

    def test_clean_numeric_scientific(self, processor):
        """Test _clean_numeric with scientific notation"""
        result = processor._clean_numeric("1.5e-3")
        assert result == 0.0015

    def test_clean_numeric_nan(self, processor):
        """Test _clean_numeric with NaN input"""
        result = processor._clean_numeric(np.nan)
        assert pd.isna(result)

    def test_clean_numeric_with_special_chars(self, processor):
        """Test _clean_numeric with special characters"""
        result = processor._clean_numeric("$1.23")
        assert result == 1.23

    def test_classify_series_manufacturing(self, processor):
        """Test _classify_series with manufacturing SIC code"""
        s = pd.Series(["3711", "2500", "3000"])
        result = processor._classify_series(s)
        assert all(result == "Manufacturing")

    def test_classify_series_finance(self, processor):
        """Test _classify_series with finance SIC code"""
        s = pd.Series(["6000", "6200", "6500"])
        result = processor._classify_series(s)
        assert all(result == "Finance, Insurance and Real Estate")

    def test_classify_series_services(self, processor):
        """Test _classify_series with services SIC code"""
        s = pd.Series(["7000", "8000", "8500"])
        result = processor._classify_series(s)
        assert all(result == "Services")

    def test_classify_series_other(self, processor):
        """Test _classify_series with invalid/other codes"""
        s = pd.Series([np.nan, "ABC", "99999"])
        result = processor._classify_series(s)
        assert all(result == "Other")

    def test_classify_series_mixed(self, processor):
        """Test _classify_series with mixed codes"""
        s = pd.Series(["3711", "6000", "7000", np.nan])
        result = processor._classify_series(s)
        expected = pd.Series([
            "Manufacturing",
            "Finance, Insurance and Real Estate",
            "Services",
            "Other"
        ])
        assert all(result == expected)

    def test_month_split_train(self, processor):
        """Test _month_split for training period"""
        ym = pd.Period("2010-06", "M")
        assert processor._month_split(ym) == "train"

    def test_month_split_val(self, processor):
        """Test _month_split for validation period"""
        ym = pd.Period("2015-06", "M")
        assert processor._month_split(ym) == "val"

    def test_month_split_test(self, processor):
        """Test _month_split for test period"""
        ym = pd.Period("2020-06", "M")
        assert processor._month_split(ym) == "test"

    def test_month_split_boundary_train_start(self, processor):
        """Test _month_split at train period start boundary"""
        ym = pd.Period("2005-01", "M")
        assert processor._month_split(ym) == "train"

    def test_month_split_boundary_train_end(self, processor):
        """Test _month_split at train period end boundary"""
        ym = pd.Period("2012-12", "M")
        assert processor._month_split(ym) == "train"

    def test_month_split_boundary_val_start(self, processor):
        """Test _month_split at validation period start boundary"""
        ym = pd.Period("2013-01", "M")
        assert processor._month_split(ym) == "val"

    def test_month_split_boundary_val_end(self, processor):
        """Test _month_split at validation period end boundary"""
        ym = pd.Period("2017-12", "M")
        assert processor._month_split(ym) == "val"

    def test_month_split_boundary_test_start(self, processor):
        """Test _month_split at test period start boundary"""
        ym = pd.Period("2018-01", "M")
        assert processor._month_split(ym) == "test"

    # Instance method tests

    def test_clean_crsp(self, processor, sample_crsp_data):
        """Test _clean_crsp method"""
        result = processor._clean_crsp(sample_crsp_data)

        # Check date conversion
        assert pd.api.types.is_datetime64_any_dtype(result["date"])

        # Check RET cleaning
        assert result["RET"].iloc[0] == 0.05
        assert pd.isna(result["RET"].iloc[1])
        assert result["RET"].iloc[2] == -0.02

        # Check RETX cleaning
        assert result["RETX"].iloc[0] == 0.04

        # Check industry classification
        assert "industry" in result.columns
        assert all(result["industry"] == "Manufacturing")

        # Check time features
        assert "year_month" in result.columns
        assert "year" in result.columns
        assert "month" in result.columns
        assert result["year"].iloc[0] == 2010
        assert result["month"].iloc[0] == 1

    def test_clean_ff(self, processor, sample_ff_data):
        """Test _clean_ff method"""
        result = processor._clean_ff(sample_ff_data)

        # Should only keep valid YYYYMM rows
        assert len(result) == 3

        # Check date column
        assert "date" in result.columns
        assert isinstance(result["date"].iloc[0], pd.Period)

        # Check RF normalization (divided by 100)
        assert result["RF"].iloc[0] == 0.001

        # Check all factor columns are present
        for col in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]:
            assert col in result.columns
            assert pd.api.types.is_float_dtype(result[col])

    def test_merge_ff(self, processor, sample_crsp_data):
        """Test _merge_ff method"""
        # Prepare CRSP data
        crsp = processor._clean_crsp(sample_crsp_data)

        # Prepare FF data with all factors
        ff_data = pd.DataFrame({
            "date": pd.period_range("2010-01", periods=3, freq="M"),
            "Mkt-RF": [0.025, 0.018, -0.005],
            "SMB": [0.005, 0.003, -0.002],
            "HML": [0.008, 0.006, -0.003],
            "RMW": [0.004, 0.002, -0.001],
            "CMA": [0.003, 0.001, -0.002],
            "RF": [0.001, 0.001, 0.0005],
        })

        result = processor._merge_ff(crsp, ff_data)

        # Check rf column exists and is properly merged
        assert "rf" in result.columns
        assert not result["rf"].isna().all()

        # Check all FF factors are merged
        for col in ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]:
            assert col in result.columns
            assert not result[col].isna().all()

    def test_merge_ff_forward_fills_all_factors(self, processor):
        """Test _merge_ff forward fills all FF factors"""
        crsp = pd.DataFrame({
            "date": pd.to_datetime(["2010-01-31", "2010-02-28", "2010-03-31", "2010-04-30"]),
            "PERMNO": [12345, 12345, 12345, 12345],
            "year_month": pd.period_range("2010-01", periods=4, freq="M"),
        })

        # FF data only has first 2 months
        ff_data = pd.DataFrame({
            "date": pd.period_range("2010-01", periods=2, freq="M"),
            "Mkt-RF": [0.025, 0.018],
            "SMB": [0.005, 0.003],
            "HML": [0.008, 0.006],
            "RMW": [0.004, 0.002],
            "CMA": [0.003, 0.001],
            "RF": [0.001, 0.001],
        })

        result = processor._merge_ff(crsp, ff_data)

        # Last two rows should be forward filled
        assert result["rf"].iloc[2] == 0.001
        assert result["rf"].iloc[3] == 0.001
        assert result["Mkt-RF"].iloc[3] == 0.018

    def test_features(self, processor):
        """Test _features method"""
        df = pd.DataFrame({
            "RETX": [0.05, 0.03, 0.02],
            "vwretd": [0.04, 0.02, 0.01],
            "rf": [0.001, 0.001, 0.0005],
        })

        result = processor._features(df)

        # Check excess returns are calculated
        assert "excess_stock" in result.columns
        assert "excess_mkt" in result.columns

        # Check calculation correctness
        assert result["excess_stock"].iloc[0] == pytest.approx(0.049)
        assert result["excess_mkt"].iloc[0] == pytest.approx(0.039)

    def test_make_lagged_features(self, processor):
        """Test make_lagged_features method"""
        df = pd.DataFrame({
            "PERMNO": [12345] * 10,
            "date": pd.date_range("2010-01-31", periods=10, freq="ME"),
            "RETX": np.random.randn(10) * 0.05,
            "vwretd": np.random.randn(10) * 0.03,
            "split": ["train"] * 10,
        })

        w = 3
        result, feat_cols = processor.make_lagged_features(df, w=w)

        # Check feature columns are created
        assert len(feat_cols) == w
        for k in range(w):
            assert f"RETX_lag{k}" in result.columns

        # Check target columns exist
        assert "r_next" in result.columns
        assert "mkt_next" in result.columns

        # Check NaN rows are removed
        assert not result.isna().any().any()

        # Result should be shorter due to lag and lead requirements
        assert len(result) < len(df)

    def test_make_lagged_features_multiple_stocks(self, processor):
        """Test make_lagged_features with multiple stocks"""
        df = pd.DataFrame({
            "PERMNO": [12345] * 5 + [67890] * 5,
            "date": pd.date_range("2010-01-31", periods=5, freq="ME").tolist() * 2,
            "RETX": np.random.randn(10) * 0.05,
            "vwretd": np.random.randn(10) * 0.03,
            "split": ["train"] * 10,
        })

        result, feat_cols = processor.make_lagged_features(df, w=2)

        # Check that lags don't cross stock boundaries
        permnos = result["PERMNO"].unique()
        assert len(permnos) == 2

        # Each stock should have valid lagged features
        for permno in permnos:
            stock_data = result[result["PERMNO"] == permno]
            assert len(stock_data) > 0

    def test_make_lagged_features_with_ff(self, processor):
        """Test make_lagged_features with Fama-French factors"""
        df = pd.DataFrame({
            "PERMNO": [12345] * 10,
            "date": pd.date_range("2010-01-31", periods=10, freq="ME"),
            "RETX": np.random.randn(10) * 0.05,
            "vwretd": np.random.randn(10) * 0.03,
            "split": ["train"] * 10,
            "Mkt-RF": np.random.randn(10) * 0.02,
            "SMB": np.random.randn(10) * 0.01,
            "HML": np.random.randn(10) * 0.01,
            "RMW": np.random.randn(10) * 0.01,
            "CMA": np.random.randn(10) * 0.01,
            "rf": np.random.randn(10) * 0.001,
        })

        w = 3
        result, feat_cols = processor.make_lagged_features(df, w=w, with_ff=True)

        # Check RETX lag columns
        for k in range(w):
            assert f"RETX_lag{k}" in feat_cols

        # Check FF factor lag columns are included
        ff_factors = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "rf"]
        for factor in ff_factors:
            for k in range(w):
                assert f"{factor}_lag{k}" in feat_cols
                assert f"{factor}_lag{k}" in result.columns

        # Total features = w (RETX lags) + w * 6 (FF factor lags)
        expected_num_features = w + w * 6
        assert len(feat_cols) == expected_num_features

    def test_make_lagged_features_with_ff_false(self, processor):
        """Test make_lagged_features with with_ff=False excludes FF factors"""
        df = pd.DataFrame({
            "PERMNO": [12345] * 10,
            "date": pd.date_range("2010-01-31", periods=10, freq="ME"),
            "RETX": np.random.randn(10) * 0.05,
            "vwretd": np.random.randn(10) * 0.03,
            "split": ["train"] * 10,
            "Mkt-RF": np.random.randn(10) * 0.02,
            "SMB": np.random.randn(10) * 0.01,
            "HML": np.random.randn(10) * 0.01,
            "RMW": np.random.randn(10) * 0.01,
            "CMA": np.random.randn(10) * 0.01,
            "rf": np.random.randn(10) * 0.001,
        })

        w = 3
        result, feat_cols = processor.make_lagged_features(df, w=w, with_ff=False)

        # Only RETX lag columns should be present
        assert len(feat_cols) == w
        for k in range(w):
            assert f"RETX_lag{k}" in feat_cols

        # FF factor columns should not be in feat_cols
        ff_factors = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "rf"]
        for factor in ff_factors:
            for k in range(w):
                assert f"{factor}_lag{k}" not in feat_cols

    def test_create_sample(self, processor):
        """Test _create_sample method"""
        # Create synthetic data for the full date range
        dates = pd.date_range("2005-01-31", "2023-12-31", freq="ME")
        permnos = [10001, 10002, 10003, 20001, 20002]
        industries = ["Manufacturing", "Manufacturing", "Manufacturing",
                     "Finance, Insurance and Real Estate", "Finance, Insurance and Real Estate"]

        data = []
        for date in dates:
            for permno, industry in zip(permnos, industries):
                data.append({
                    "date": date,
                    "PERMNO": permno,
                    "industry": industry,
                    "year_month": date.to_period("M"),
                })

        df = pd.DataFrame(data)
        result = processor._create_sample(df)

        # Check split column is added
        assert "split" in result.columns

        # Check date range filtering
        assert result["date"].min() >= pd.Timestamp("2005-01-01")
        assert result["date"].max() <= pd.Timestamp("2023-12-31")

        # Check sampling by industry
        assert "industry" in result.columns
        assert len(result["PERMNO"].unique()) <= 20  # Max 10 per industry * 2 industries


class TestIntegration:
    """Integration tests for the full pipeline"""

    @pytest.fixture
    def processor(self):
        """Fixture to provide DataProcessor instance"""
        config = DataConfig()
        return DataProcessor(config)

    def test_clean_crsp_preserves_columns(self, processor):
        """Test that _clean_crsp preserves all input columns"""
        df = pd.DataFrame({
            "date": ["2010-01-31"],
            "PERMNO": [12345],
            "RET": ["0.05"],
            "RETX": ["0.04"],
            "SICCD": ["3711"],
            "vwretd": [0.03],
            "TICKER": ["AAPL"],
        })
        df["date"] = pd.to_datetime(df["date"])

        result = processor._clean_crsp(df)

        # Original columns should be preserved
        assert "PERMNO" in result.columns
        assert "TICKER" in result.columns
        assert "vwretd" in result.columns

    def test_pipeline_features_with_rf(self, processor):
        """Test feature creation pipeline with risk-free rate"""
        crsp = pd.DataFrame({
            "date": pd.to_datetime(["2010-01-31", "2010-02-28"]),
            "PERMNO": [12345, 12345],
            "RETX": [0.05, 0.03],
            "vwretd": [0.04, 0.02],
            "SICCD": ["3711", "3711"],
        })
        crsp = processor._clean_crsp(crsp)

        ff = pd.DataFrame({
            "date": pd.period_range("2010-01", periods=2, freq="M"),
            "Mkt-RF": [0.025, 0.018],
            "SMB": [0.005, 0.003],
            "HML": [0.008, 0.006],
            "RMW": [0.004, 0.002],
            "CMA": [0.003, 0.001],
            "RF": [0.001, 0.001],
        })

        merged = processor._merge_ff(crsp, ff)
        result = processor._features(merged)

        # Check full pipeline produces expected features
        assert "excess_stock" in result.columns
        assert "excess_mkt" in result.columns
        assert "rf" in result.columns

        # Verify calculations
        expected_excess_stock_0 = 0.05 - 0.001
        assert result["excess_stock"].iloc[0] == pytest.approx(expected_excess_stock_0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])