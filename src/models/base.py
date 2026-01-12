"""
Machine learning models for Corporate Earnings Prediction.

This module implements various ML models including baseline and advanced
algorithms for earnings prediction.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from ..utils.core import get_device, Timer


class BaseModel(ABC):
    """Abstract base class for all models."""
    
    def __init__(self, name: str):
        """Initialize the model.
        
        Args:
            name: Model name
        """
        self.name = name
        self.logger = logging.getLogger(__name__)
        self.is_fitted = False
    
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit the model to training data.
        
        Args:
            X: Training features
            y: Training target
        """
        pass
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data.
        
        Args:
            X: Features to predict on
            
        Returns:
            Predictions
        """
        pass
    
    def get_feature_importance(self) -> Optional[np.ndarray]:
        """Get feature importance if available.
        
        Returns:
            Feature importance array or None
        """
        return None


class LinearRegressionModel(BaseModel):
    """Linear regression model."""
    
    def __init__(self, **kwargs):
        """Initialize linear regression model.
        
        Args:
            **kwargs: Additional arguments for LinearRegression
        """
        super().__init__("Linear Regression")
        self.model = LinearRegression(**kwargs)
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit the linear regression model."""
        with Timer(f"Training {self.name}"):
            self.model.fit(X, y)
            self.is_fitted = True
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        return self.model.predict(X)
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature coefficients."""
        if not self.is_fitted:
            return None
        return np.abs(self.model.coef_)


class RidgeRegressionModel(BaseModel):
    """Ridge regression model."""
    
    def __init__(self, alpha: float = 1.0, **kwargs):
        """Initialize ridge regression model.
        
        Args:
            alpha: Regularization strength
            **kwargs: Additional arguments for Ridge
        """
        super().__init__("Ridge Regression")
        self.model = Ridge(alpha=alpha, **kwargs)
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit the ridge regression model."""
        with Timer(f"Training {self.name}"):
            self.model.fit(X, y)
            self.is_fitted = True
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        return self.model.predict(X)
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature coefficients."""
        if not self.is_fitted:
            return None
        return np.abs(self.model.coef_)


class XGBoostModel(BaseModel):
    """XGBoost regression model."""
    
    def __init__(self, **kwargs):
        """Initialize XGBoost model.
        
        Args:
            **kwargs: Additional arguments for XGBRegressor
        """
        super().__init__("XGBoost")
        self.model = XGBRegressor(**kwargs)
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit the XGBoost model."""
        with Timer(f"Training {self.name}"):
            self.model.fit(X, y)
            self.is_fitted = True
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        return self.model.predict(X)
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature importance."""
        if not self.is_fitted:
            return None
        return self.model.feature_importances_


class LightGBMModel(BaseModel):
    """LightGBM regression model."""
    
    def __init__(self, **kwargs):
        """Initialize LightGBM model.
        
        Args:
            **kwargs: Additional arguments for LGBMRegressor
        """
        super().__init__("LightGBM")
        self.model = LGBMRegressor(**kwargs)
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit the LightGBM model."""
        with Timer(f"Training {self.name}"):
            self.model.fit(X, y)
            self.is_fitted = True
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        return self.model.predict(X)
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature importance."""
        if not self.is_fitted:
            return None
        return self.model.feature_importances_


class RandomForestModel(BaseModel):
    """Random Forest regression model."""
    
    def __init__(self, **kwargs):
        """Initialize Random Forest model.
        
        Args:
            **kwargs: Additional arguments for RandomForestRegressor
        """
        super().__init__("Random Forest")
        self.model = RandomForestRegressor(**kwargs)
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit the Random Forest model."""
        with Timer(f"Training {self.name}"):
            self.model.fit(X, y)
            self.is_fitted = True
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        return self.model.predict(X)
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature importance."""
        if not self.is_fitted:
            return None
        return self.model.feature_importances_


class NeuralNetworkModel(BaseModel):
    """Neural Network model using PyTorch."""
    
    def __init__(
        self,
        input_size: int,
        hidden_layers: List[int] = [64, 32],
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        epochs: int = 100,
        early_stopping_patience: int = 10,
        device: str = "auto"
    ):
        """Initialize neural network model.
        
        Args:
            input_size: Number of input features
            hidden_layers: List of hidden layer sizes
            dropout_rate: Dropout rate
            learning_rate: Learning rate
            batch_size: Batch size
            epochs: Number of epochs
            early_stopping_patience: Early stopping patience
            device: Device to use
        """
        super().__init__("Neural Network")
        self.input_size = input_size
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.early_stopping_patience = early_stopping_patience
        self.device = get_device(device)
        
        self.model = self._build_model()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        self.train_losses = []
        self.val_losses = []
    
    def _build_model(self) -> nn.Module:
        """Build the neural network architecture."""
        layers = []
        prev_size = self.input_size
        
        for hidden_size in self.hidden_layers:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate)
            ])
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, 1))
        
        return nn.Sequential(*layers).to(self.device)
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit the neural network model."""
        with Timer(f"Training {self.name}"):
            # Convert to tensors
            X_tensor = torch.FloatTensor(X.values).to(self.device)
            y_tensor = torch.FloatTensor(y.values).to(self.device)
            
            # Create data loader
            dataset = TensorDataset(X_tensor, y_tensor)
            dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
            
            # Training loop
            best_loss = float('inf')
            patience_counter = 0
            
            for epoch in range(self.epochs):
                self.model.train()
                epoch_loss = 0
                
                for batch_X, batch_y in dataloader:
                    self.optimizer.zero_grad()
                    outputs = self.model(batch_X).squeeze()
                    loss = self.criterion(outputs, batch_y)
                    loss.backward()
                    self.optimizer.step()
                    epoch_loss += loss.item()
                
                avg_loss = epoch_loss / len(dataloader)
                self.train_losses.append(avg_loss)
                
                # Early stopping
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= self.early_stopping_patience:
                    self.logger.info(f"Early stopping at epoch {epoch}")
                    break
                
                if epoch % 10 == 0:
                    self.logger.info(f"Epoch {epoch}, Loss: {avg_loss:.4f}")
            
            self.is_fitted = True
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X.values).to(self.device)
            predictions = self.model(X_tensor).squeeze().cpu().numpy()
        
        return predictions


class ModelEnsemble(BaseModel):
    """Ensemble model combining multiple base models."""
    
    def __init__(self, models: List[BaseModel], weights: Optional[List[float]] = None):
        """Initialize ensemble model.
        
        Args:
            models: List of base models
            weights: Optional weights for each model
        """
        super().__init__("Ensemble")
        self.models = models
        self.weights = weights or [1.0] * len(models)
        
        if len(self.weights) != len(self.models):
            raise ValueError("Number of weights must match number of models")
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit all models in the ensemble."""
        with Timer(f"Training {self.name}"):
            for model in self.models:
                model.fit(X, y)
            self.is_fitted = True
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make ensemble predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        predictions = []
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        # Weighted average
        predictions = np.array(predictions)
        weights = np.array(self.weights)
        weights = weights / weights.sum()  # Normalize weights
        
        ensemble_pred = np.average(predictions, axis=0, weights=weights)
        return ensemble_pred


class ModelFactory:
    """Factory for creating model instances."""
    
    @staticmethod
    def create_model(model_type: str, **kwargs) -> BaseModel:
        """Create a model instance.
        
        Args:
            model_type: Type of model to create
            **kwargs: Model-specific arguments
            
        Returns:
            Model instance
        """
        model_classes = {
            "linear_regression": LinearRegressionModel,
            "ridge": RidgeRegressionModel,
            "xgboost": XGBoostModel,
            "lightgbm": LightGBMModel,
            "random_forest": RandomForestModel,
            "neural_network": NeuralNetworkModel
        }
        
        if model_type not in model_classes:
            raise ValueError(f"Unknown model type: {model_type}")
        
        return model_classes[model_type](**kwargs)
    
    @staticmethod
    def create_ensemble(models_config: List[Dict[str, Any]]) -> ModelEnsemble:
        """Create an ensemble model.
        
        Args:
            models_config: List of model configurations
            
        Returns:
            Ensemble model
        """
        models = []
        for config in models_config:
            model_type = config.pop("type")
            model = ModelFactory.create_model(model_type, **config)
            models.append(model)
        
        return ModelEnsemble(models)
