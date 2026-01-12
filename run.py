#!/usr/bin/env python3
"""
Quick start script for Corporate Earnings Prediction.

This script provides a simple way to run the complete pipeline
from data generation to model training and evaluation.
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.utils.core import setup_logging, set_random_seed, load_config
from src.data.loader import FinancialDataGenerator, DataLoader
from src.features.engineering import FeatureEngineer
from src.models.base import ModelFactory
from src.models.evaluation import ModelEvaluator
from src.backtest.engine import BacktestEngine, BacktestConfig


def main():
    """Run the complete pipeline."""
    print("🚀 Starting Corporate Earnings Prediction Pipeline")
    print("=" * 60)
    
    # Setup
    setup_logging(log_level="INFO")
    set_random_seed(42)
    
    # Create directories
    os.makedirs("data", exist_ok=True)
    os.makedirs("assets", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    print("📊 Step 1: Generating synthetic financial data...")
    
    # Generate data
    generator = FinancialDataGenerator(seed=42)
    
    market_data = generator.generate_market_data(
        n_samples=1000,
        n_companies=10,
        start_date="2020-01-01",
        end_date="2023-12-31"
    )
    
    fundamentals = generator.generate_fundamentals(market_data)
    economic_indicators = generator.generate_economic_indicators()
    labels = generator.generate_labels(fundamentals, forecast_horizon=3)
    
    # Save data
    data_loader = DataLoader()
    data_loader.save_data(market_data, "market_data.csv")
    data_loader.save_data(fundamentals, "fundamentals.csv")
    data_loader.save_data(economic_indicators, "economic_indicators.csv")
    data_loader.save_data(labels, "labels.csv")
    
    print(f"✓ Generated {len(market_data)} market records")
    print(f"✓ Generated {len(fundamentals)} fundamental records")
    print(f"✓ Generated {len(labels)} label records")
    
    print("\n🔧 Step 2: Creating features...")
    
    # Create features
    feature_engineer = FeatureEngineer()
    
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
    
    # Prepare features
    feature_columns = [
        'revenue_growth', 'profit_margin', 'debt_to_equity', 'current_ratio', 'roe',
        'pe_ratio', 'pb_ratio', 'price_momentum_3m', 'price_momentum_12m',
        'volatility_3m', 'volume_trend', 'gdp_growth', 'inflation_rate',
        'interest_rate', 'market_sentiment'
    ]
    
    X, y, feature_names = feature_engineer.prepare_features(
        combined_features, feature_columns, 'target_eps'
    )
    
    print(f"✓ Created {len(feature_names)} features")
    print(f"✓ Prepared {len(X)} samples")
    
    print("\n🤖 Step 3: Training models...")
    
    # Time-based split
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # Scale features
    X_train_scaled, X_test_scaled = feature_engineer.scale_features(X_train, X_test)
    
    # Train models
    models = [
        ModelFactory.create_model("linear_regression"),
        ModelFactory.create_model("ridge", alpha=1.0),
        ModelFactory.create_model("xgboost", n_estimators=100, random_state=42),
        ModelFactory.create_model("lightgbm", n_estimators=100, random_state=42),
        ModelFactory.create_model("random_forest", n_estimators=100, random_state=42)
    ]
    
    evaluator = ModelEvaluator()
    results = []
    
    for model in models:
        print(f"  Training {model.name}...")
        
        result = evaluator.evaluate_model(
            model,
            X_train_scaled,
            y_train,
            X_test_scaled,
            y_test,
            feature_names
        )
        
        results.append(result)
        
        # Print results
        report = evaluator.create_evaluation_report(result)
        print(f"  {model.name} Results:")
        print(f"    Test RMSE: {result['test_metrics']['rmse']:.4f}")
        print(f"    Test R²: {result['test_metrics']['r2']:.4f}")
        print(f"    Hit Rate: {result['financial_metrics']['hit_rate']:.2%}")
    
    print("\n📈 Step 4: Running backtests...")
    
    # Select best model (lowest RMSE)
    best_model_idx = min(range(len(results)), key=lambda i: results[i]['test_metrics']['rmse'])
    best_model = models[best_model_idx]
    best_result = results[best_model_idx]
    
    print(f"Using best model: {best_model.name}")
    
    # Create predictions for backtest
    predictions = best_result['predictions']['test']
    test_indices = X_test.index
    
    prediction_df = pd.DataFrame({
        'date': combined_features.loc[test_indices, 'date'],
        'symbol': combined_features.loc[test_indices, 'symbol'],
        'prediction': predictions
    })
    
    # Run backtest
    backtest_config = BacktestConfig(
        initial_capital=100000,
        transaction_cost=0.001,
        slippage=0.0005,
        max_position_size=0.1
    )
    
    backtest_engine = BacktestEngine(backtest_config)
    backtest_results = backtest_engine.run_backtest(
        prediction_df,
        market_data,
        strategy_type="long_only"
    )
    
    # Print backtest results
    metrics = backtest_results['performance_metrics']
    print(f"✓ Backtest completed:")
    print(f"  Total Return: {metrics['total_return']:.2%}")
    print(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    print(f"  Max Drawdown: {metrics['max_drawdown']:.2%}")
    print(f"  Win Rate: {metrics['win_rate']:.2%}")
    print(f"  Total Trades: {metrics['total_trades']}")
    
    print("\n🎉 Pipeline completed successfully!")
    print("\nTo run the interactive demo, use:")
    print("  streamlit run demo/app.py")
    
    print("\n⚠️  REMINDER: This is for research and educational purposes only.")
    print("   Do not use for actual investment decisions.")


if __name__ == "__main__":
    main()
