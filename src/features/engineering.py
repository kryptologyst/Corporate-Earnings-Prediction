"""
Feature engineering for Corporate Earnings Prediction.

This module handles feature creation, selection, and preprocessing
for the earnings prediction models.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple, Union
import logging
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_regression

from ..utils.core import calculate_returns, calculate_volatility


class FeatureEngineer:
    """Feature engineering for earnings prediction."""
    
    def __init__(self):
        """Initialize the feature engineer."""
        self.logger = logging.getLogger(__name__)
        self.scaler = None
        self.feature_selector = None
        self.feature_names = []
    
    def create_technical_features(
        self,
        market_data: pd.DataFrame,
        lookback_windows: List[int] = [3, 6, 12]
    ) -> pd.DataFrame:
        """Create technical features from market data.
        
        Args:
            market_data: Market data DataFrame
            lookback_windows: List of lookback windows in months
            
        Returns:
            DataFrame with technical features
        """
        self.logger.info("Creating technical features")
        
        features = []
        
        for symbol in market_data['symbol'].unique():
            symbol_data = market_data[market_data['symbol'] == symbol].copy()
            symbol_data = symbol_data.sort_values('date').reset_index(drop=True)
            
            symbol_features = []
            
            for _, row in symbol_data.iterrows():
                feature_row = {
                    'date': row['date'],
                    'symbol': symbol,
                    'close': row['close'],
                    'volume': row['volume']
                }
                
                # Price momentum features
                for window in lookback_windows:
                    if len(symbol_data) >= window:
                        past_price = symbol_data.iloc[max(0, len(symbol_data) - window)]['close']
                        momentum = (row['close'] - past_price) / past_price
                        feature_row[f'price_momentum_{window}m'] = momentum
                    else:
                        feature_row[f'price_momentum_{window}m'] = 0
                
                # Volatility features
                if len(symbol_data) >= 20:
                    recent_prices = symbol_data.tail(20)['close'].values
                    returns = calculate_returns(recent_prices)
                    volatility = np.std(returns) * np.sqrt(252)  # Annualized
                    feature_row['volatility_3m'] = volatility
                else:
                    feature_row['volatility_3m'] = 0
                
                # Volume features
                if len(symbol_data) >= 20:
                    recent_volumes = symbol_data.tail(20)['volume'].values
                    avg_volume = np.mean(recent_volumes)
                    volume_trend = (row['volume'] - avg_volume) / avg_volume
                    feature_row['volume_trend'] = volume_trend
                else:
                    feature_row['volume_trend'] = 0
                
                # Price-to-volume ratio
                feature_row['price_volume_ratio'] = row['close'] / row['volume']
                
                symbol_features.append(feature_row)
            
            features.extend(symbol_features)
        
        df = pd.DataFrame(features)
        df = df.sort_values(['symbol', 'date']).reset_index(drop=True)
        
        self.logger.info(f"Created {len(df)} technical feature records")
        return df
    
    def create_fundamental_features(
        self,
        fundamentals: pd.DataFrame
    ) -> pd.DataFrame:
        """Create fundamental features from financial data.
        
        Args:
            fundamentals: Fundamental data DataFrame
            
        Returns:
            DataFrame with fundamental features
        """
        self.logger.info("Creating fundamental features")
        
        features = []
        
        for symbol in fundamentals['symbol'].unique():
            symbol_data = fundamentals[fundamentals['symbol'] == symbol].copy()
            symbol_data = symbol_data.sort_values('date').reset_index(drop=True)
            
            symbol_features = []
            
            for _, row in symbol_data.iterrows():
                feature_row = {
                    'date': row['date'],
                    'symbol': symbol
                }
                
                # Direct fundamental ratios
                feature_row['revenue_growth'] = row['revenue_growth']
                feature_row['profit_margin'] = row['profit_margin']
                feature_row['debt_to_equity'] = row['debt_to_equity']
                feature_row['current_ratio'] = row['current_ratio']
                feature_row['roe'] = row['roe']
                feature_row['pe_ratio'] = row['pe_ratio']
                feature_row['pb_ratio'] = row['pb_ratio']
                
                # Derived features
                feature_row['asset_turnover'] = row['revenue'] / row['total_assets']
                feature_row['equity_multiplier'] = row['total_assets'] / row['total_equity']
                feature_row['gross_margin'] = row['profit_margin'] * np.random.uniform(0.8, 1.2)
                
                # Growth rates (if we have historical data)
                if len(symbol_data) > 1:
                    prev_row = symbol_data.iloc[max(0, len(symbol_data) - 2)]
                    feature_row['revenue_growth_rate'] = (
                        row['revenue'] - prev_row['revenue']
                    ) / prev_row['revenue'] if prev_row['revenue'] != 0 else 0
                    
                    feature_row['eps_growth_rate'] = (
                        row['eps'] - prev_row['eps']
                    ) / prev_row['eps'] if prev_row['eps'] != 0 else 0
                else:
                    feature_row['revenue_growth_rate'] = 0
                    feature_row['eps_growth_rate'] = 0
                
                symbol_features.append(feature_row)
            
            features.extend(symbol_features)
        
        df = pd.DataFrame(features)
        df = df.sort_values(['symbol', 'date']).reset_index(drop=True)
        
        self.logger.info(f"Created {len(df)} fundamental feature records")
        return df
    
    def create_economic_features(
        self,
        economic_indicators: pd.DataFrame
    ) -> pd.DataFrame:
        """Create economic features from indicators.
        
        Args:
            economic_indicators: Economic indicators DataFrame
            
        Returns:
            DataFrame with economic features
        """
        self.logger.info("Creating economic features")
        
        features = []
        
        for _, row in economic_indicators.iterrows():
            feature_row = {
                'date': row['date'],
                'gdp_growth': row['gdp_growth'],
                'inflation_rate': row['inflation_rate'],
                'interest_rate': row['interest_rate'],
                'market_sentiment': row['market_sentiment']
            }
            
            # Derived economic features
            feature_row['real_interest_rate'] = row['interest_rate'] - row['inflation_rate']
            feature_row['yield_curve_slope'] = np.random.uniform(-0.5, 2.0)  # Simulated
            feature_row['credit_spread'] = np.random.uniform(0.01, 0.05)  # Simulated
            
            features.append(feature_row)
        
        df = pd.DataFrame(features)
        df = df.sort_values('date').reset_index(drop=True)
        
        self.logger.info(f"Created {len(df)} economic feature records")
        return df
    
    def combine_features(
        self,
        technical_features: pd.DataFrame,
        fundamental_features: pd.DataFrame,
        economic_features: pd.DataFrame,
        labels: pd.DataFrame
    ) -> pd.DataFrame:
        """Combine all features into a single dataset.
        
        Args:
            technical_features: Technical features DataFrame
            fundamental_features: Fundamental features DataFrame
            economic_features: Economic features DataFrame
            labels: Labels DataFrame
            
        Returns:
            Combined features DataFrame
        """
        self.logger.info("Combining all features")
        
        # Merge features by date and symbol
        combined = labels.copy()
        
        # Merge technical features
        combined = combined.merge(
            technical_features,
            on=['date', 'symbol'],
            how='left'
        )
        
        # Merge fundamental features
        combined = combined.merge(
            fundamental_features,
            on=['date', 'symbol'],
            how='left'
        )
        
        # Merge economic features (forward fill for all symbols)
        combined = combined.merge(
            economic_features,
            on='date',
            how='left'
        )
        
        # Forward fill missing values
        combined = combined.fillna(method='ffill')
        
        # Remove rows with missing target
        combined = combined.dropna(subset=['target_eps'])
        
        self.logger.info(f"Combined features: {len(combined)} records")
        return combined
    
    def select_features(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_names: List[str],
        k: int = 20
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Select best features using statistical tests.
        
        Args:
            X: Feature matrix
            y: Target variable
            feature_names: List of feature names
            k: Number of features to select
            
        Returns:
            Tuple of (selected_features, selected_feature_names)
        """
        self.logger.info(f"Selecting top {k} features")
        
        # Initialize feature selector
        self.feature_selector = SelectKBest(score_func=f_regression, k=k)
        
        # Fit and transform
        X_selected = self.feature_selector.fit_transform(X, y)
        
        # Get selected feature names
        selected_indices = self.feature_selector.get_support(indices=True)
        selected_feature_names = [feature_names[i] for i in selected_indices]
        
        self.logger.info(f"Selected features: {selected_feature_names}")
        
        return pd.DataFrame(X_selected, columns=selected_feature_names), selected_feature_names
    
    def scale_features(
        self,
        X_train: pd.DataFrame,
        X_test: Optional[pd.DataFrame] = None,
        scaler_type: str = "standard"
    ) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
        """Scale features using specified scaler.
        
        Args:
            X_train: Training features
            X_test: Optional test features
            scaler_type: Type of scaler ("standard" or "robust")
            
        Returns:
            Scaled features
        """
        self.logger.info(f"Scaling features using {scaler_type} scaler")
        
        if scaler_type == "standard":
            self.scaler = StandardScaler()
        elif scaler_type == "robust":
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaler type: {scaler_type}")
        
        # Fit scaler on training data
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
        
        if X_test is not None:
            # Transform test data
            X_test_scaled = self.scaler.transform(X_test)
            X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def prepare_features(
        self,
        combined_data: pd.DataFrame,
        feature_columns: List[str],
        target_column: str = "target_eps"
    ) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """Prepare features for modeling.
        
        Args:
            combined_data: Combined features DataFrame
            feature_columns: List of feature column names
            target_column: Target column name
            
        Returns:
            Tuple of (features, target, feature_names)
        """
        self.logger.info("Preparing features for modeling")
        
        # Select features and target
        X = combined_data[feature_columns].copy()
        y = combined_data[target_column].copy()
        
        # Remove any remaining NaN values
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]
        
        # Store feature names
        self.feature_names = feature_columns
        
        self.logger.info(f"Prepared {len(X)} samples with {len(feature_columns)} features")
        
        return X, y, feature_columns
