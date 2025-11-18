"""
Evaluation metrics for load forecasting
"""

import torch
import numpy as np
from typing import Union, Dict


def RMSE(predictions: Union[torch.Tensor, np.ndarray],
         targets: Union[torch.Tensor, np.ndarray]) -> float:
    """
    Root Mean Squared Error

    Args:
        predictions: Predicted values
        targets: True values

    Returns:
        RMSE value
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    mse = np.mean((predictions - targets) ** 2)
    return np.sqrt(mse)


def MAE(predictions: Union[torch.Tensor, np.ndarray],
        targets: Union[torch.Tensor, np.ndarray]) -> float:
    """
    Mean Absolute Error

    Args:
        predictions: Predicted values
        targets: True values

    Returns:
        MAE value
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    return np.mean(np.abs(predictions - targets))


def MAPE(predictions: Union[torch.Tensor, np.ndarray],
         targets: Union[torch.Tensor, np.ndarray],
         epsilon: float = 1e-8) -> float:
    """
    Mean Absolute Percentage Error

    Args:
        predictions: Predicted values
        targets: True values
        epsilon: Small value to avoid division by zero

    Returns:
        MAPE value in percentage
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    # Avoid division by zero
    mask = np.abs(targets) > epsilon
    if not mask.any():
        return 0.0

    return np.mean(np.abs((targets[mask] - predictions[mask]) / targets[mask])) * 100


def MSE(predictions: Union[torch.Tensor, np.ndarray],
        targets: Union[torch.Tensor, np.ndarray]) -> float:
    """
    Mean Squared Error

    Args:
        predictions: Predicted values
        targets: True values

    Returns:
        MSE value
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    return np.mean((predictions - targets) ** 2)


def R2_Score(predictions: Union[torch.Tensor, np.ndarray],
             targets: Union[torch.Tensor, np.ndarray]) -> float:
    """
    R-squared (coefficient of determination)

    Args:
        predictions: Predicted values
        targets: True values

    Returns:
        R2 score
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)

    if ss_tot == 0:
        return 0.0

    return 1 - (ss_res / ss_tot)


def SMAPE(predictions: Union[torch.Tensor, np.ndarray],
          targets: Union[torch.Tensor, np.ndarray],
          epsilon: float = 1e-8) -> float:
    """
    Symmetric Mean Absolute Percentage Error

    Args:
        predictions: Predicted values
        targets: True values
        epsilon: Small value to avoid division by zero

    Returns:
        SMAPE value in percentage
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    denominator = (np.abs(targets) + np.abs(predictions) + epsilon)
    return np.mean(2 * np.abs(predictions - targets) / denominator) * 100


def calculate_metrics(
    predictions: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray]
) -> Dict[str, float]:
    """
    Calculate all metrics at once

    Args:
        predictions: Predicted values
        targets: True values

    Returns:
        Dictionary with all metrics
    """
    metrics = {
        'rmse': RMSE(predictions, targets),
        'mae': MAE(predictions, targets),
        'mape': MAPE(predictions, targets),
        'mse': MSE(predictions, targets),
        'r2': R2_Score(predictions, targets),
        'smape': SMAPE(predictions, targets)
    }

    return metrics


def print_metrics(metrics: Dict[str, float], prefix: str = ""):
    """
    Pretty print metrics

    Args:
        metrics: Dictionary of metrics
        prefix: Prefix to add to the output
    """
    if prefix:
        print(f"\n{prefix}")
        print("=" * 50)

    for metric_name, value in metrics.items():
        print(f"{metric_name.upper():10s}: {value:.4f}")

    if prefix:
        print("=" * 50)


class MetricsTracker:
    """
    Track metrics over time
    """

    def __init__(self):
        self.history = {}

    def update(self, metrics: Dict[str, float], round_num: int):
        """
        Update metrics for a given round

        Args:
            metrics: Dictionary of metrics
            round_num: Round number
        """
        for metric_name, value in metrics.items():
            if metric_name not in self.history:
                self.history[metric_name] = []

            self.history[metric_name].append((round_num, value))

    def get_best(self, metric_name: str, mode: str = 'min') -> tuple:
        """
        Get the best value for a metric

        Args:
            metric_name: Name of the metric
            mode: 'min' or 'max'

        Returns:
            Tuple of (round_num, best_value)
        """
        if metric_name not in self.history or not self.history[metric_name]:
            return None, None

        if mode == 'min':
            best_idx = np.argmin([v for _, v in self.history[metric_name]])
        else:
            best_idx = np.argmax([v for _, v in self.history[metric_name]])

        return self.history[metric_name][best_idx]

    def get_latest(self, metric_name: str) -> tuple:
        """
        Get the latest value for a metric

        Args:
            metric_name: Name of the metric

        Returns:
            Tuple of (round_num, value)
        """
        if metric_name not in self.history or not self.history[metric_name]:
            return None, None

        return self.history[metric_name][-1]

    def get_history(self, metric_name: str) -> list:
        """Get history for a specific metric"""
        return self.history.get(metric_name, [])

    def get_all_metrics(self) -> list:
        """Get list of all tracked metrics"""
        return list(self.history.keys())

    def __repr__(self) -> str:
        return f"MetricsTracker(metrics={list(self.history.keys())})"
