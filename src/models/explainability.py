"""
Model explainability using SHAP for Corporate Earnings Prediction.

This module provides SHAP-based explanations for model predictions
to understand feature contributions and model behavior.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
import logging
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logging.warning("SHAP not available. Install with: pip install shap")

from ..utils.core import Timer


class SHAPExplainer:
    """SHAP-based model explainer."""
    
    def __init__(self):
        """Initialize the SHAP explainer."""
        self.logger = logging.getLogger(__name__)
        self.explainers = {}
        
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP is required for explainability. Install with: pip install shap")
    
    def create_explainer(
        self,
        model,
        X_train: pd.DataFrame,
        model_type: str = "auto"
    ) -> shap.Explainer:
        """Create a SHAP explainer for the model.
        
        Args:
            model: Trained model
            X_train: Training data
            model_type: Type of model ("tree", "linear", "neural", "auto")
            
        Returns:
            SHAP explainer
        """
        self.logger.info(f"Creating SHAP explainer for {model.name}")
        
        if model_type == "auto":
            model_type = self._detect_model_type(model)
        
        if model_type == "tree":
            explainer = shap.TreeExplainer(model.model)
        elif model_type == "linear":
            explainer = shap.LinearExplainer(model.model, X_train)
        elif model_type == "neural":
            # For neural networks, we'll use a simpler approach
            explainer = shap.Explainer(model.predict, X_train)
        else:
            # Generic explainer
            explainer = shap.Explainer(model.predict, X_train)
        
        self.explainers[model.name] = explainer
        return explainer
    
    def _detect_model_type(self, model) -> str:
        """Detect the type of model for SHAP explainer selection."""
        model_name = model.name.lower()
        
        if any(name in model_name for name in ["xgboost", "lightgbm", "random_forest", "gradient"]):
            return "tree"
        elif any(name in model_name for name in ["linear", "ridge", "lasso"]):
            return "linear"
        elif "neural" in model_name:
            return "neural"
        else:
            return "generic"
    
    def explain_predictions(
        self,
        model,
        X: pd.DataFrame,
        feature_names: List[str],
        max_samples: int = 100
    ) -> Dict[str, Union[np.ndarray, pd.DataFrame]]:
        """Explain model predictions using SHAP.
        
        Args:
            model: Trained model
            X: Features to explain
            feature_names: List of feature names
            max_samples: Maximum number of samples to explain
            
        Returns:
            Dictionary with SHAP values and explanations
        """
        self.logger.info(f"Explaining predictions for {model.name}")
        
        # Limit samples for performance
        if len(X) > max_samples:
            X_sample = X.sample(n=max_samples, random_state=42)
        else:
            X_sample = X
        
        # Get or create explainer
        if model.name not in self.explainers:
            explainer = self.create_explainer(model, X_sample)
        else:
            explainer = self.explainers[model.name]
        
        # Calculate SHAP values
        with Timer(f"Calculating SHAP values for {model.name}"):
            shap_values = explainer.shap_values(X_sample)
        
        # Handle different SHAP value formats
        if isinstance(shap_values, list):
            shap_values = shap_values[0]  # Take first output for regression
        
        # Create results
        results = {
            'shap_values': shap_values,
            'feature_values': X_sample.values,
            'feature_names': feature_names,
            'base_value': explainer.expected_value if hasattr(explainer, 'expected_value') else 0,
            'predictions': model.predict(X_sample)
        }
        
        return results
    
    def plot_feature_importance(
        self,
        shap_values: np.ndarray,
        feature_names: List[str],
        title: str = "Feature Importance",
        save_path: Optional[str] = None
    ) -> None:
        """Plot feature importance using SHAP values.
        
        Args:
            shap_values: SHAP values array
            feature_names: List of feature names
            title: Plot title
            save_path: Optional path to save plot
        """
        # Calculate mean absolute SHAP values
        mean_shap = np.mean(np.abs(shap_values), axis=0)
        
        # Sort features by importance
        sorted_indices = np.argsort(mean_shap)[::-1]
        sorted_features = [feature_names[i] for i in sorted_indices]
        sorted_values = mean_shap[sorted_indices]
        
        # Plot
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(sorted_features)), sorted_values)
        plt.yticks(range(len(sorted_features)), sorted_features)
        plt.xlabel("Mean |SHAP value|")
        plt.title(title)
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_waterfall(
        self,
        shap_values: np.ndarray,
        feature_values: np.ndarray,
        feature_names: List[str],
        sample_idx: int = 0,
        title: str = "SHAP Waterfall Plot",
        save_path: Optional[str] = None
    ) -> None:
        """Plot SHAP waterfall for a single prediction.
        
        Args:
            shap_values: SHAP values array
            feature_values: Feature values array
            feature_names: List of feature names
            sample_idx: Index of sample to explain
            title: Plot title
            save_path: Optional path to save plot
        """
        # Get SHAP values for the sample
        sample_shap = shap_values[sample_idx]
        sample_features = feature_values[sample_idx]
        
        # Sort by absolute SHAP value
        sorted_indices = np.argsort(np.abs(sample_shap))[::-1]
        
        # Create waterfall data
        cumulative = 0
        features = []
        values = []
        colors = []
        
        for idx in sorted_indices:
            features.append(f"{feature_names[idx]} = {sample_features[idx]:.3f}")
            values.append(sample_shap[idx])
            colors.append('red' if sample_shap[idx] < 0 else 'blue')
        
        # Plot waterfall
        fig, ax = plt.subplots(figsize=(12, 8))
        
        y_pos = np.arange(len(features))
        bars = ax.barh(y_pos, values, color=colors, alpha=0.7)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features)
        ax.set_xlabel("SHAP Value")
        ax.set_title(title)
        ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        
        # Add value labels
        for i, (bar, value) in enumerate(zip(bars, values)):
            ax.text(value + (0.01 if value >= 0 else -0.01), bar.get_y() + bar.get_height()/2,
                   f'{value:.3f}', ha='left' if value >= 0 else 'right', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_summary(
        self,
        shap_values: np.ndarray,
        feature_values: np.ndarray,
        feature_names: List[str],
        title: str = "SHAP Summary Plot",
        save_path: Optional[str] = None
    ) -> None:
        """Plot SHAP summary plot.
        
        Args:
            shap_values: SHAP values array
            feature_values: Feature values array
            feature_names: List of feature names
            title: Plot title
            save_path: Optional path to save plot
        """
        # Create summary plot
        plt.figure(figsize=(10, 8))
        
        # Calculate feature importance
        feature_importance = np.mean(np.abs(shap_values), axis=0)
        
        # Sort features by importance
        sorted_indices = np.argsort(feature_importance)[::-1]
        
        # Plot
        for i, idx in enumerate(sorted_indices[:10]):  # Top 10 features
            plt.scatter(shap_values[:, idx], [i] * len(shap_values), 
                       c=feature_values[:, idx], cmap='viridis', alpha=0.6)
        
        plt.yticks(range(min(10, len(sorted_indices))), 
                  [feature_names[i] for i in sorted_indices[:10]])
        plt.xlabel("SHAP Value")
        plt.title(title)
        plt.colorbar(label="Feature Value")
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_dependence(
        self,
        shap_values: np.ndarray,
        feature_values: np.ndarray,
        feature_names: List[str],
        feature_idx: int,
        title: str = "SHAP Dependence Plot",
        save_path: Optional[str] = None
    ) -> None:
        """Plot SHAP dependence plot for a specific feature.
        
        Args:
            shap_values: SHAP values array
            feature_values: Feature values array
            feature_names: List of feature names
            feature_idx: Index of feature to plot
            title: Plot title
            save_path: Optional path to save plot
        """
        plt.figure(figsize=(10, 6))
        
        plt.scatter(feature_values[:, feature_idx], shap_values[:, feature_idx], alpha=0.6)
        plt.xlabel(feature_names[feature_idx])
        plt.ylabel("SHAP Value")
        plt.title(f"{title}: {feature_names[feature_idx]}")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_explanation_report(
        self,
        model,
        X: pd.DataFrame,
        feature_names: List[str],
        sample_indices: Optional[List[int]] = None,
        save_dir: str = "assets"
    ) -> Dict[str, str]:
        """Create a comprehensive explanation report.
        
        Args:
            model: Trained model
            X: Features to explain
            feature_names: List of feature names
            sample_indices: Indices of specific samples to explain
            save_dir: Directory to save plots
            
        Returns:
            Dictionary with saved plot paths
        """
        self.logger.info(f"Creating explanation report for {model.name}")
        
        # Explain predictions
        explanations = self.explain_predictions(model, X, feature_names)
        
        saved_plots = {}
        
        # Feature importance plot
        importance_path = f"{save_dir}/shap_importance_{model.name}.png"
        self.plot_feature_importance(
            explanations['shap_values'],
            feature_names,
            f"Feature Importance - {model.name}",
            importance_path
        )
        saved_plots['importance'] = importance_path
        
        # Summary plot
        summary_path = f"{save_dir}/shap_summary_{model.name}.png"
        self.plot_summary(
            explanations['shap_values'],
            explanations['feature_values'],
            feature_names,
            f"SHAP Summary - {model.name}",
            summary_path
        )
        saved_plots['summary'] = summary_path
        
        # Waterfall plots for specific samples
        if sample_indices is None:
            sample_indices = [0, len(X)//2, len(X)-1]  # First, middle, last
        
        for i, sample_idx in enumerate(sample_indices):
            if sample_idx < len(X):
                waterfall_path = f"{save_dir}/shap_waterfall_{model.name}_sample_{sample_idx}.png"
                self.plot_waterfall(
                    explanations['shap_values'],
                    explanations['feature_values'],
                    feature_names,
                    sample_idx,
                    f"SHAP Waterfall - {model.name} (Sample {sample_idx})",
                    waterfall_path
                )
                saved_plots[f'waterfall_{sample_idx}'] = waterfall_path
        
        # Dependence plots for top features
        feature_importance = np.mean(np.abs(explanations['shap_values']), axis=0)
        top_features = np.argsort(feature_importance)[::-1][:3]
        
        for i, feature_idx in enumerate(top_features):
            dependence_path = f"{save_dir}/shap_dependence_{model.name}_feature_{feature_idx}.png"
            self.plot_dependence(
                explanations['shap_values'],
                explanations['feature_values'],
                feature_names,
                feature_idx,
                f"SHAP Dependence - {model.name} ({feature_names[feature_idx]})",
                dependence_path
            )
            saved_plots[f'dependence_{feature_idx}'] = dependence_path
        
        self.logger.info(f"Explanation report saved to {save_dir}")
        return saved_plots
    
    def get_feature_contributions(
        self,
        shap_values: np.ndarray,
        feature_names: List[str],
        sample_idx: int = 0
    ) -> pd.DataFrame:
        """Get feature contributions for a specific sample.
        
        Args:
            shap_values: SHAP values array
            feature_names: List of feature names
            sample_idx: Index of sample
            
        Returns:
            DataFrame with feature contributions
        """
        sample_shap = shap_values[sample_idx]
        
        contributions = pd.DataFrame({
            'feature': feature_names,
            'shap_value': sample_shap,
            'abs_shap_value': np.abs(sample_shap)
        })
        
        contributions = contributions.sort_values('abs_shap_value', ascending=False)
        return contributions
