# Corporate Earnings Prediction AI Project

## DISCLAIMER: RESEARCH AND EDUCATIONAL PURPOSES ONLY

**This project is for research and educational purposes only. It is NOT investment advice. The models, predictions, and backtests may be inaccurate and should not be used for actual trading or investment decisions. Past performance does not guarantee future results. Always consult with qualified financial professionals before making investment decisions.**

## Overview

This project implements machine learning models for corporate earnings prediction using fundamental financial data, market indicators, and economic factors. The system provides:

- Multiple ML models (Linear Regression, XGBoost, Neural Networks)
- Proper time-series validation with walk-forward analysis
- Realistic backtesting with transaction costs
- Model interpretability using SHAP
- Interactive Streamlit demo

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the demo:**
   ```bash
   streamlit run demo/app.py
   ```

3. **Train models:**
   ```bash
   python scripts/train.py --config configs/default.yaml
   ```

4. **Run backtests:**
   ```bash
   python scripts/backtest.py --config configs/backtest.yaml
   ```

## Project Structure

```
├── src/                    # Source code
│   ├── data/              # Data loading and preprocessing
│   ├── features/          # Feature engineering
│   ├── labels/            # Label generation
│   ├── models/            # ML models
│   ├── backtest/          # Backtesting framework
│   ├── risk/              # Risk management
│   └── utils/             # Utilities
├── data/                  # Data storage
├── configs/               # Configuration files
├── scripts/               # Training and evaluation scripts
├── notebooks/             # Jupyter notebooks
├── tests/                 # Unit tests
├── assets/                # Generated plots and results
└── demo/                  # Streamlit demo app
```

## Dataset Schema

The project uses synthetic financial data with the following structure:

- **market_data.csv**: OHLCV data with datetime index
- **fundamentals.csv**: Financial ratios and metrics
- **labels.csv**: Forward earnings targets
- **economic_indicators.csv**: Macroeconomic data

## Models

- **Baseline**: Linear Regression
- **Tree-based**: XGBoost, LightGBM
- **Neural Networks**: Multi-layer perceptron with PyTorch
- **Ensemble**: Voting and stacking methods

## Evaluation Metrics

### ML Metrics
- RMSE, MAE, SMAPE for regression
- R² for goodness of fit
- Cross-validation scores

### Financial Metrics
- Information Ratio
- Sharpe Ratio
- Maximum Drawdown
- Hit Rate (directional accuracy)

## Configuration

Models and experiments are configured via YAML files in `configs/`. Key parameters:

- Data paths and preprocessing
- Model hyperparameters
- Validation strategy
- Backtesting parameters

## Safety Features

- Time-based data splits (no data leakage)
- Walk-forward validation
- Purged cross-validation for overlapping samples
- Automatic leakage detection
- Reproducible random seeds

## Contributing

1. Follow PEP 8 style guidelines
2. Add type hints to all functions
3. Include docstrings for all classes and functions
4. Write tests for new functionality
5. Update documentation as needed

## License

This project is for educational and research purposes only. See LICENSE file for details.
# Corporate-Earnings-Prediction
