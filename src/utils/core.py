"""
Core utilities for the Corporate Earnings Prediction project.

This module provides essential utilities including device detection,
random seeding, logging setup, and common helper functions.
"""

import os
import random
import logging
from typing import Any, Dict, Optional, Union
import numpy as np
import torch
import yaml
from pathlib import Path


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Set up logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
    """
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    handlers = [logging.StreamHandler()]
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )


def set_random_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # Ensure deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_preference: str = "auto") -> torch.device:
    """Get the best available device for computation.
    
    Args:
        device_preference: Device preference ("auto", "cpu", "cuda", "mps")
        
    Returns:
        PyTorch device object
    """
    if device_preference == "cpu":
        return torch.device("cpu")
    elif device_preference == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    elif device_preference == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    elif device_preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    else:
        return torch.device("cpu")


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def save_config(config: Dict[str, Any], config_path: Union[str, Path]) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
    """
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, 'w') as file:
        yaml.dump(config, file, default_flow_style=False, indent=2)


def ensure_directory(path: Union[str, Path]) -> None:
    """Ensure directory exists, create if it doesn't.
    
    Args:
        path: Directory path
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def format_currency(value: float, currency: str = "USD") -> str:
    """Format value as currency.
    
    Args:
        value: Numeric value
        currency: Currency code
        
    Returns:
        Formatted currency string
    """
    if currency == "USD":
        return f"${value:,.2f}"
    else:
        return f"{value:,.2f} {currency}"


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format value as percentage.
    
    Args:
        value: Numeric value (0.1 = 10%)
        decimals: Number of decimal places
        
    Returns:
        Formatted percentage string
    """
    return f"{value * 100:.{decimals}f}%"


class Timer:
    """Simple timer context manager."""
    
    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        
    def __enter__(self):
        import time
        self.start_time = time.time()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        import time
        elapsed = time.time() - self.start_time
        logging.info(f"{self.name} completed in {elapsed:.2f} seconds")


def validate_data_leakage(
    train_data: np.ndarray,
    test_data: np.ndarray,
    time_col: Optional[np.ndarray] = None
) -> bool:
    """Validate that there's no data leakage between train and test sets.
    
    Args:
        train_data: Training data
        test_data: Test data
        time_col: Optional time column for temporal validation
        
    Returns:
        True if no leakage detected, False otherwise
    """
    if time_col is not None:
        train_max_time = np.max(time_col[train_data])
        test_min_time = np.min(time_col[test_data])
        
        if train_max_time >= test_min_time:
            logging.warning("Potential data leakage detected: train max time >= test min time")
            return False
    
    return True


def calculate_returns(prices: np.ndarray, periods: int = 1) -> np.ndarray:
    """Calculate returns from price series.
    
    Args:
        prices: Price series
        periods: Number of periods for return calculation
        
    Returns:
        Returns series
    """
    returns = np.zeros_like(prices)
    returns[periods:] = (prices[periods:] - prices[:-periods]) / prices[:-periods]
    return returns


def calculate_volatility(returns: np.ndarray, window: int = 20) -> np.ndarray:
    """Calculate rolling volatility.
    
    Args:
        returns: Returns series
        window: Rolling window size
        
    Returns:
        Rolling volatility series
    """
    volatility = np.zeros_like(returns)
    for i in range(window, len(returns)):
        volatility[i] = np.std(returns[i-window:i])
    return volatility
