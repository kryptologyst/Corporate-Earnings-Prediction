"""
Simple test for the Corporate Earnings Prediction system.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.utils.core import set_random_seed, get_device
from src.data.loader import FinancialDataGenerator
from src.features.engineering import FeatureEngineer
from src.models.base import ModelFactory


def test_data_generation():
    """Test data generation functionality."""
    set_random_seed(42)
    
    generator = FinancialDataGenerator(seed=42)
    
    # Generate small dataset
    market_data = generator.generate_market_data(n_samples=100, n_companies=3)
    fundamentals = generator.generate_fundamentals(market_data)
    
    # Basic checks
    assert len(market_data) > 0
    assert len(fundamentals) > 0
    assert 'close' in market_data.columns
    assert 'eps' in fundamentals.columns
    
    print("✓ Data generation test passed")


def test_feature_engineering():
    """Test feature engineering functionality."""
    set_random_seed(42)
    
    generator = FinancialDataGenerator(seed=42)
    market_data = generator.generate_market_data(n_samples=100, n_companies=3)
    fundamentals = generator.generate_fundamentals(market_data)
    
    feature_engineer = FeatureEngineer()
    
    # Create features
    technical_features = feature_engineer.create_technical_features(market_data)
    fundamental_features = feature_engineer.create_fundamental_features(fundamentals)
    
    assert len(technical_features) > 0
    assert len(fundamental_features) > 0
    assert 'price_momentum_3m' in technical_features.columns
    assert 'revenue_growth' in fundamental_features.columns
    
    print("✓ Feature engineering test passed")


def test_model_creation():
    """Test model creation functionality."""
    # Test different model types
    models = [
        ModelFactory.create_model("linear_regression"),
        ModelFactory.create_model("ridge", alpha=1.0),
        ModelFactory.create_model("xgboost", n_estimators=10),
        ModelFactory.create_model("lightgbm", n_estimators=10),
        ModelFactory.create_model("random_forest", n_estimators=10)
    ]
    
    for model in models:
        assert model.name is not None
        assert not model.is_fitted
    
    print("✓ Model creation test passed")


def test_model_training():
    """Test model training functionality."""
    set_random_seed(42)
    
    # Create simple synthetic data
    X = pd.DataFrame({
        'feature1': np.random.normal(0, 1, 100),
        'feature2': np.random.normal(0, 1, 100)
    })
    y = pd.Series(2 * X['feature1'] + 3 * X['feature2'] + np.random.normal(0, 0.1, 100))
    
    # Train a simple model
    model = ModelFactory.create_model("linear_regression")
    model.fit(X, y)
    
    assert model.is_fitted
    
    # Test prediction
    predictions = model.predict(X)
    assert len(predictions) == len(X)
    assert not np.isnan(predictions).any()
    
    print("✓ Model training test passed")


def test_device_detection():
    """Test device detection functionality."""
    device = get_device("auto")
    assert device is not None
    
    print("✓ Device detection test passed")


def run_all_tests():
    """Run all tests."""
    print("Running Corporate Earnings Prediction tests...\n")
    
    try:
        test_data_generation()
        test_feature_engineering()
        test_model_creation()
        test_model_training()
        test_device_detection()
        
        print("\n🎉 All tests passed successfully!")
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
