"""
Evaluation metrics and validation for Corporate Earnings Prediction.

This module provides comprehensive evaluation metrics including both
ML metrics and financial metrics for earnings prediction models.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
import logging
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error
)
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt
import seaborn as sns

from ..utils.core import Timer, format_percentage, format_currency


class MetricsCalculator:
    """Calculate various evaluation metrics."""
    
    def __init__(self):
        """Initialize the metrics calculator."""
        self.logger = logging.getLogger(__name__)
    
    def calculate_ml_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Calculate machine learning metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of ML metrics
        """
        metrics = {}
        
        # Regression metrics
        metrics['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))
        metrics['mae'] = mean_absolute_error(y_true, y_pred)
        metrics['r2'] = r2_score(y_true, y_pred)
        
        # Additional metrics
        metrics['mape'] = mean_absolute_percentage_error(y_true, y_pred)
        metrics['smape'] = self._calculate_smape(y_true, y_pred)
        metrics['mase'] = self._calculate_mase(y_true, y_pred)
        
        return metrics
    
    def calculate_financial_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        returns: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Calculate financial metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            returns: Optional returns for financial calculations
            
        Returns:
            Dictionary of financial metrics
        """
        metrics = {}
        
        # Directional accuracy
        true_direction = np.sign(np.diff(y_true))
        pred_direction = np.sign(np.diff(y_pred))
        metrics['hit_rate'] = np.mean(true_direction == pred_direction)
        
        # Information ratio (if returns provided)
        if returns is not None:
            excess_returns = returns - np.mean(returns)
            tracking_error = np.std(excess_returns)
            if tracking_error > 0:
                metrics['information_ratio'] = np.mean(excess_returns) / tracking_error
            else:
                metrics['information_ratio'] = 0
        
        # Sharpe ratio (simplified)
        if returns is not None:
            if np.std(returns) > 0:
                metrics['sharpe_ratio'] = np.mean(returns) / np.std(returns)
            else:
                metrics['sharpe_ratio'] = 0
        
        return metrics
    
    def _calculate_smape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Symmetric Mean Absolute Percentage Error."""
        return np.mean(
            2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))
        )
    
    def _calculate_mase(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Scaled Error."""
        mae = mean_absolute_error(y_true, y_pred)
        naive_mae = mean_absolute_error(y_true[1:], y_true[:-1])
        return mae / naive_mae if naive_mae > 0 else float('inf')


class TimeSeriesValidator:
    """Time series cross-validation for earnings prediction."""
    
    def __init__(self, n_splits: int = 5, test_size: float = 0.2, gap: int = 1):
        """Initialize time series validator.
        
        Args:
            n_splits: Number of CV splits
            test_size: Size of test set
            gap: Gap between train and test sets
        """
        self.n_splits = n_splits
        self.test_size = test_size
        self.gap = gap
        self.logger = logging.getLogger(__name__)
    
    def walk_forward_validation(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model,
        feature_names: List[str]
    ) -> Dict[str, List[float]]:
        """Perform walk-forward validation.
        
        Args:
            X: Features DataFrame
            y: Target Series
            model: Model to validate
            feature_names: List of feature names
            
        Returns:
            Dictionary of validation results
        """
        self.logger.info("Performing walk-forward validation")
        
        # Sort by date if available
        if 'date' in X.columns:
            X = X.sort_values('date')
            y = y.loc[X.index]
        
        n_samples = len(X)
        test_size_samples = int(n_samples * self.test_size)
        
        results = {
            'train_rmse': [],
            'test_rmse': [],
            'train_mae': [],
            'test_mae': [],
            'train_r2': [],
            'test_r2': [],
            'hit_rate': []
        }
        
        for i in range(self.n_splits):
            # Calculate split indices
            test_start = n_samples - test_size_samples - (i * test_size_samples // self.n_splits)
            test_end = test_start + test_size_samples
            
            train_end = test_start - self.gap
            
            if train_end <= 0 or test_start <= 0:
                continue
            
            # Split data
            X_train = X.iloc[:train_end]
            y_train = y.iloc[:train_end]
            X_test = X.iloc[test_start:test_end]
            y_test = y.iloc[test_start:test_end]
            
            if len(X_train) == 0 or len(X_test) == 0:
                continue
            
            # Train and predict
            model.fit(X_train, y_train)
            
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)
            
            # Calculate metrics
            train_metrics = MetricsCalculator().calculate_ml_metrics(y_train, train_pred)
            test_metrics = MetricsCalculator().calculate_ml_metrics(y_test, test_pred)
            financial_metrics = MetricsCalculator().calculate_financial_metrics(y_test, test_pred)
            
            # Store results
            results['train_rmse'].append(train_metrics['rmse'])
            results['test_rmse'].append(test_metrics['rmse'])
            results['train_mae'].append(train_metrics['mae'])
            results['test_mae'].append(test_metrics['mae'])
            results['train_r2'].append(train_metrics['r2'])
            results['test_r2'].append(test_metrics['r2'])
            results['hit_rate'].append(financial_metrics['hit_rate'])
            
            self.logger.info(
                f"Split {i+1}: Test RMSE={test_metrics['rmse']:.4f}, "
                f"Test R²={test_metrics['r2']:.4f}, Hit Rate={financial_metrics['hit_rate']:.4f}"
            )
        
        return results
    
    def purged_cv_validation(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model,
        feature_names: List[str],
        purge_length: int = 1,
        embargo_length: int = 1
    ) -> Dict[str, List[float]]:
        """Perform purged cross-validation for overlapping samples.
        
        Args:
            X: Features DataFrame
            y: Target Series
            model: Model to validate
            feature_names: List of feature names
            purge_length: Length of purge period
            embargo_length: Length of embargo period
            
        Returns:
            Dictionary of validation results
        """
        self.logger.info("Performing purged cross-validation")
        
        # This is a simplified implementation
        # In practice, you'd need to handle overlapping samples more carefully
        return self.walk_forward_validation(X, y, model, feature_names)


class ModelEvaluator:
    """Comprehensive model evaluation."""
    
    def __init__(self):
        """Initialize the model evaluator."""
        self.logger = logging.getLogger(__name__)
        self.metrics_calculator = MetricsCalculator()
        self.validator = TimeSeriesValidator()
    
    def evaluate_model(
        self,
        model,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        feature_names: List[str],
        validation_method: str = "walk_forward"
    ) -> Dict[str, Union[float, Dict[str, List[float]]]]:
        """Evaluate a model comprehensively.
        
        Args:
            model: Model to evaluate
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            feature_names: List of feature names
            validation_method: Validation method to use
            
        Returns:
            Dictionary of evaluation results
        """
        with Timer(f"Evaluating {model.name}"):
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)
            
            # Calculate metrics
            train_metrics = self.metrics_calculator.calculate_ml_metrics(y_train, train_pred)
            test_metrics = self.metrics_calculator.calculate_ml_metrics(y_test, test_pred)
            financial_metrics = self.metrics_calculator.calculate_financial_metrics(y_test, test_pred)
            
            # Cross-validation
            if validation_method == "walk_forward":
                cv_results = self.validator.walk_forward_validation(
                    X_train, y_train, model, feature_names
                )
            else:
                cv_results = {}
            
            # Feature importance
            feature_importance = model.get_feature_importance()
            if feature_importance is not None:
                feature_importance_dict = dict(zip(feature_names, feature_importance))
            else:
                feature_importance_dict = {}
            
            results = {
                'model_name': model.name,
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'financial_metrics': financial_metrics,
                'cv_results': cv_results,
                'feature_importance': feature_importance_dict,
                'predictions': {
                    'train': train_pred,
                    'test': test_pred
                }
            }
            
            return results
    
    def create_evaluation_report(
        self,
        results: Dict[str, Union[float, Dict[str, List[float]]]]
    ) -> str:
        """Create a formatted evaluation report.
        
        Args:
            results: Evaluation results dictionary
            
        Returns:
            Formatted report string
        """
        report = f"\n{'='*60}\n"
        report += f"MODEL EVALUATION REPORT: {results['model_name']}\n"
        report += f"{'='*60}\n\n"
        
        # Test metrics
        test_metrics = results['test_metrics']
        report += "TEST METRICS:\n"
        report += f"  RMSE: {test_metrics['rmse']:.4f}\n"
        report += f"  MAE:  {test_metrics['mae']:.4f}\n"
        report += f"  R²:   {test_metrics['r2']:.4f}\n"
        report += f"  MAPE: {test_metrics['mape']:.4f}\n"
        report += f"  SMAPE:{test_metrics['smape']:.4f}\n\n"
        
        # Financial metrics
        financial_metrics = results['financial_metrics']
        report += "FINANCIAL METRICS:\n"
        report += f"  Hit Rate: {format_percentage(financial_metrics['hit_rate'])}\n"
        if 'information_ratio' in financial_metrics:
            report += f"  Information Ratio: {financial_metrics['information_ratio']:.4f}\n"
        if 'sharpe_ratio' in financial_metrics:
            report += f"  Sharpe Ratio: {financial_metrics['sharpe_ratio']:.4f}\n"
        report += "\n"
        
        # Cross-validation results
        cv_results = results['cv_results']
        if cv_results:
            report += "CROSS-VALIDATION RESULTS:\n"
            report += f"  Test RMSE (mean ± std): {np.mean(cv_results['test_rmse']):.4f} ± {np.std(cv_results['test_rmse']):.4f}\n"
            report += f"  Test R² (mean ± std):   {np.mean(cv_results['test_r2']):.4f} ± {np.std(cv_results['test_r2']):.4f}\n"
            report += f"  Hit Rate (mean ± std):  {np.mean(cv_results['hit_rate']):.4f} ± {np.std(cv_results['hit_rate']):.4f}\n\n"
        
        # Feature importance
        feature_importance = results['feature_importance']
        if feature_importance:
            report += "TOP 10 FEATURES BY IMPORTANCE:\n"
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            for i, (feature, importance) in enumerate(sorted_features[:10]):
                report += f"  {i+1:2d}. {feature}: {importance:.4f}\n"
        
        report += f"\n{'='*60}\n"
        
        return report
    
    def plot_evaluation_results(
        self,
        results: Dict[str, Union[float, Dict[str, List[float]]]],
        save_path: Optional[str] = None
    ) -> None:
        """Plot evaluation results.
        
        Args:
            results: Evaluation results dictionary
            save_path: Optional path to save plots
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f"Model Evaluation: {results['model_name']}", fontsize=16)
        
        # Actual vs Predicted
        test_pred = results['predictions']['test']
        # Note: We need y_test for this plot, but it's not in results
        # This would need to be passed separately
        
        # Feature importance
        feature_importance = results['feature_importance']
        if feature_importance:
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            features, importances = zip(*sorted_features[:10])
            
            axes[0, 0].barh(features, importances)
            axes[0, 0].set_title("Top 10 Feature Importance")
            axes[0, 0].set_xlabel("Importance")
        
        # Cross-validation results
        cv_results = results['cv_results']
        if cv_results:
            axes[0, 1].boxplot([cv_results['test_rmse'], cv_results['test_r2']], 
                              labels=['RMSE', 'R²'])
            axes[0, 1].set_title("Cross-Validation Results")
            axes[0, 1].set_ylabel("Score")
        
        # Metrics comparison
        test_metrics = results['test_metrics']
        metrics_names = ['RMSE', 'MAE', 'R²', 'MAPE']
        metrics_values = [test_metrics['rmse'], test_metrics['mae'], 
                         test_metrics['r2'], test_metrics['mape']]
        
        axes[1, 0].bar(metrics_names, metrics_values)
        axes[1, 0].set_title("Test Metrics")
        axes[1, 0].set_ylabel("Value")
        
        # Financial metrics
        financial_metrics = results['financial_metrics']
        fin_metrics_names = ['Hit Rate']
        fin_metrics_values = [financial_metrics['hit_rate']]
        
        if 'information_ratio' in financial_metrics:
            fin_metrics_names.append('Info Ratio')
            fin_metrics_values.append(financial_metrics['information_ratio'])
        
        axes[1, 1].bar(fin_metrics_names, fin_metrics_values)
        axes[1, 1].set_title("Financial Metrics")
        axes[1, 1].set_ylabel("Value")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
