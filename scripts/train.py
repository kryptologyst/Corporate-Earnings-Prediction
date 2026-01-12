#!/usr/bin/env python3
"""
Main training script for Corporate Earnings Prediction.

This script generates synthetic data, trains multiple models, evaluates them,
and runs backtests to demonstrate the earnings prediction system.
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd
import numpy as np
import yaml

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.utils.core import setup_logging, set_random_seed, load_config, Timer
from src.data.loader import FinancialDataGenerator, DataLoader
from src.features.engineering import FeatureEngineer
from src.models.base import ModelFactory, ModelEnsemble
from src.models.evaluation import ModelEvaluator
from src.backtest.engine import BacktestEngine, BacktestConfig


def generate_data(config: Dict[str, Any]) -> None:
    """Generate synthetic financial data."""
    logger = logging.getLogger(__name__)
    
    with Timer("Data generation"):
        logger.info("Generating synthetic financial data")
        
        # Initialize data generator
        generator = FinancialDataGenerator(seed=config.get('random_seed', 42))
        
        # Generate data
        market_data = generator.generate_market_data(
            n_samples=config['data']['n_samples'],
            n_companies=config['data']['n_companies'],
            start_date=config['data']['start_date'],
            end_date=config['data']['end_date']
        )
        
        fundamentals = generator.generate_fundamentals(market_data)
        economic_indicators = generator.generate_economic_indicators(
            config['data']['start_date'],
            config['data']['end_date']
        )
        labels = generator.generate_labels(
            fundamentals,
            config['data']['forecast_horizon']
        )
        
        # Save data
        data_loader = DataLoader()
        data_loader.save_data(market_data, "market_data.csv")
        data_loader.save_data(fundamentals, "fundamentals.csv")
        data_loader.save_data(economic_indicators, "economic_indicators.csv")
        data_loader.save_data(labels, "labels.csv")
        
        logger.info("Data generation completed")


def prepare_features(config: Dict[str, Any]) -> tuple:
    """Prepare features for modeling."""
    logger = logging.getLogger(__name__)
    
    with Timer("Feature preparation"):
        logger.info("Preparing features")
        
        # Load data
        data_loader = DataLoader()
        market_data, fundamentals, economic_indicators, labels = data_loader.load_all_data()
        
        # Initialize feature engineer
        feature_engineer = FeatureEngineer()
        
        # Create features
        technical_features = feature_engineer.create_technical_features(market_data)
        fundamental_features = feature_engineer.create_fundamental_features(fundamentals)
        economic_features = feature_engineer.create_economic_features(economic_indicators)
        
        # Combine features
        combined_features = feature_engineer.combine_features(
            technical_features,
            fundamental_features,
            economic_features,
            labels
        )
        
        # Define feature columns
        feature_columns = (
            config['features']['fundamental_features'] +
            config['features']['technical_features'] +
            config['features']['economic_features']
        )
        
        # Prepare features
        X, y, feature_names = feature_engineer.prepare_features(
            combined_features,
            feature_columns,
            'target_eps'
        )
        
        logger.info(f"Prepared {len(X)} samples with {len(feature_names)} features")
        
        return X, y, feature_names, combined_features


def train_models(
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: List[str],
    config: Dict[str, Any]
) -> List[Any]:
    """Train multiple models."""
    logger = logging.getLogger(__name__)
    
    with Timer("Model training"):
        logger.info("Training multiple models")
        
        # Time-based split
        split_idx = int(len(X) * (1 - config['validation']['test_size']))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        logger.info(f"Train set: {len(X_train)} samples, Test set: {len(X_test)} samples")
        
        # Scale features
        feature_engineer = FeatureEngineer()
        X_train_scaled, X_test_scaled = feature_engineer.scale_features(
            X_train, X_test, scaler_type="standard"
        )
        
        # Initialize models
        models = []
        
        # Linear Regression
        models.append(ModelFactory.create_model("linear_regression"))
        
        # Ridge Regression
        models.append(ModelFactory.create_model("ridge", alpha=1.0))
        
        # XGBoost
        xgb_params = config['models']['xgboost']
        models.append(ModelFactory.create_model("xgboost", **xgb_params))
        
        # LightGBM
        models.append(ModelFactory.create_model("lightgbm", n_estimators=100, random_state=42))
        
        # Random Forest
        models.append(ModelFactory.create_model("random_forest", n_estimators=100, random_state=42))
        
        # Neural Network
        nn_params = config['models']['neural_network']
        nn_params['input_size'] = len(feature_names)
        models.append(ModelFactory.create_model("neural_network", **nn_params))
        
        # Train and evaluate models
        evaluator = ModelEvaluator()
        results = []
        
        for model in models:
            logger.info(f"Training {model.name}")
            
            result = evaluator.evaluate_model(
                model,
                X_train_scaled,
                y_train,
                X_test_scaled,
                y_test,
                feature_names,
                validation_method="walk_forward"
            )
            
            results.append(result)
            
            # Print evaluation report
            report = evaluator.create_evaluation_report(result)
            logger.info(report)
        
        return results, X_test_scaled, y_test


def run_backtests(
    results: List[Dict[str, Any]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    combined_features: pd.DataFrame,
    config: Dict[str, Any]
) -> None:
    """Run backtests for all models."""
    logger = logging.getLogger(__name__)
    
    with Timer("Backtesting"):
        logger.info("Running backtests")
        
        # Initialize backtest engine
        backtest_config = BacktestConfig(
            initial_capital=config['backtest']['initial_capital'],
            transaction_cost=config['backtest']['transaction_cost'],
            slippage=config['backtest']['slippage'],
            max_position_size=config['backtest']['max_position_size']
        )
        
        backtest_engine = BacktestEngine(backtest_config)
        
        # Load market data for backtesting
        data_loader = DataLoader()
        market_data = data_loader.load_market_data()
        
        # Run backtests for each model
        for result in results:
            model_name = result['model_name']
            logger.info(f"Running backtest for {model_name}")
            
            # Create predictions DataFrame
            test_predictions = result['predictions']['test']
            
            # Create predictions DataFrame with dates and symbols
            test_indices = X_test.index
            prediction_df = pd.DataFrame({
                'date': combined_features.loc[test_indices, 'date'],
                'symbol': combined_features.loc[test_indices, 'symbol'],
                'prediction': test_predictions
            })
            
            # Run backtest
            backtest_results = backtest_engine.run_backtest(
                prediction_df,
                market_data,
                strategy_type="long_only"
            )
            
            # Print backtest results
            metrics = backtest_results['performance_metrics']
            logger.info(f"\nBacktest Results for {model_name}:")
            logger.info(f"  Total Return: {metrics['total_return']:.2%}")
            logger.info(f"  Annualized Return: {metrics['annualized_return']:.2%}")
            logger.info(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
            logger.info(f"  Max Drawdown: {metrics['max_drawdown']:.2%}")
            logger.info(f"  Win Rate: {metrics['win_rate']:.2%}")
            logger.info(f"  Total Trades: {metrics['total_trades']}")
            
            # Plot results
            backtest_engine.plot_results(backtest_results)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Train Corporate Earnings Prediction models")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                       help="Path to configuration file")
    parser.add_argument("--generate-data", action="store_true",
                       help="Generate synthetic data")
    parser.add_argument("--train", action="store_true",
                       help="Train models")
    parser.add_argument("--backtest", action="store_true",
                       help="Run backtests")
    parser.add_argument("--all", action="store_true",
                       help="Run all steps")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    setup_logging(
        log_level=config.get('logging', {}).get('level', 'INFO'),
        log_file=config.get('logging', {}).get('file')
    )
    
    logger = logging.getLogger(__name__)
    logger.info("Starting Corporate Earnings Prediction training")
    
    # Set random seed
    set_random_seed(config.get('random_seed', 42))
    
    # Create necessary directories
    os.makedirs("data", exist_ok=True)
    os.makedirs("assets", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    try:
        if args.generate_data or args.all:
            generate_data(config)
        
        if args.train or args.all:
            X, y, feature_names, combined_features = prepare_features(config)
            results, X_test, y_test = train_models(X, y, feature_names, config)
        
        if args.backtest or args.all:
            if 'results' not in locals():
                X, y, feature_names, combined_features = prepare_features(config)
                results, X_test, y_test = train_models(X, y, feature_names, config)
            
            run_backtests(results, X_test, y_test, combined_features, config)
        
        logger.info("Training completed successfully")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
