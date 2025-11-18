"""
Dataset classes for load forecasting
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, List, Optional
import pandas as pd


def create_sequences(
    data: np.ndarray,
    target: np.ndarray,
    seq_length: int,
    forecast_horizon: int = 24
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sequences for time series forecasting

    Args:
        data: Feature data array of shape (n_samples, n_features)
        target: Target data array of shape (n_samples,)
        seq_length: Length of input sequence (lookback window)
        forecast_horizon: Number of steps to forecast ahead

    Returns:
        Tuple of (X, y) where:
            X: shape (n_sequences, seq_length, n_features)
            y: shape (n_sequences, forecast_horizon)
    """
    X, y = [], []

    for i in range(len(data) - seq_length - forecast_horizon + 1):
        # Input sequence
        X.append(data[i:i + seq_length])

        # Target: next 'forecast_horizon' steps
        y.append(target[i + seq_length:i + seq_length + forecast_horizon])

    return np.array(X), np.array(y)


class LoadForecastDataset(Dataset):
    """
    PyTorch Dataset for load forecasting
    """

    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        seq_length: int = 168,  # 7 days * 24 hours
        forecast_horizon: int = 24  # 24 hours ahead
    ):
        """
        Args:
            features: Feature array of shape (n_samples, n_features)
            targets: Target array of shape (n_samples,)
            seq_length: Length of input sequence
            forecast_horizon: Number of steps to forecast
        """
        self.features = features
        self.targets = targets
        self.seq_length = seq_length
        self.forecast_horizon = forecast_horizon

        # Create sequences
        self.X, self.y = create_sequences(
            features, targets, seq_length, forecast_horizon
        )

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a sample from the dataset

        Returns:
            Tuple of (features, target) as torch tensors
        """
        X = torch.FloatTensor(self.X[idx])
        y = torch.FloatTensor(self.y[idx])

        return X, y

    def get_feature_dim(self) -> int:
        """Get the number of features"""
        return self.X.shape[2]

    def get_output_dim(self) -> int:
        """Get the forecast horizon"""
        return self.forecast_horizon


class MultiHouseholdDataset:
    """
    Manages datasets for multiple households in federated learning
    """

    def __init__(
        self,
        data_dir: str,
        file_list: List[str],
        seq_length: int = 168,
        forecast_horizon: int = 24,
        batch_size: int = 32
    ):
        """
        Args:
            data_dir: Directory containing household data files
            file_list: List of CSV file names
            seq_length: Length of input sequence
            forecast_horizon: Number of steps to forecast
            batch_size: Batch size for dataloaders
        """
        self.data_dir = data_dir
        self.file_list = file_list
        self.seq_length = seq_length
        self.forecast_horizon = forecast_horizon
        self.batch_size = batch_size

        self.datasets = {}
        self.dataloaders = {}

    def add_household(
        self,
        household_id: str,
        features: np.ndarray,
        targets: np.ndarray
    ):
        """
        Add a household dataset

        Args:
            household_id: Unique identifier for the household
            features: Feature array
            targets: Target array
        """
        dataset = LoadForecastDataset(
            features=features,
            targets=targets,
            seq_length=self.seq_length,
            forecast_horizon=self.forecast_horizon
        )

        self.datasets[household_id] = dataset

        # Create dataloader
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False
        )

        self.dataloaders[household_id] = dataloader

    def get_dataset(self, household_id: str) -> Optional[LoadForecastDataset]:
        """Get dataset for a specific household"""
        return self.datasets.get(household_id)

    def get_dataloader(self, household_id: str) -> Optional[DataLoader]:
        """Get dataloader for a specific household"""
        return self.dataloaders.get(household_id)

    def get_all_households(self) -> List[str]:
        """Get list of all household IDs"""
        return list(self.datasets.keys())

    def get_num_households(self) -> int:
        """Get number of households"""
        return len(self.datasets)

    def get_total_samples(self) -> int:
        """Get total number of samples across all households"""
        return sum(len(ds) for ds in self.datasets.values())

    def get_household_sizes(self) -> dict:
        """Get sample sizes for each household"""
        return {hid: len(ds) for hid, ds in self.datasets.items()}


def create_federated_dataloaders(
    datasets: dict,
    batch_size: int = 32,
    shuffle: bool = True
) -> dict:
    """
    Create dataloaders for federated learning

    Args:
        datasets: Dictionary mapping household_id to Dataset
        batch_size: Batch size
        shuffle: Whether to shuffle data

    Returns:
        Dictionary mapping household_id to DataLoader
    """
    dataloaders = {}

    for household_id, dataset in datasets.items():
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=False,
            pin_memory=True
        )
        dataloaders[household_id] = dataloader

    return dataloaders


class SlidingWindowDataset(Dataset):
    """
    Dataset with sliding window for online learning
    """

    def __init__(
        self,
        data: pd.DataFrame,
        feature_cols: List[str],
        target_col: str,
        seq_length: int = 168,
        forecast_horizon: int = 24,
        stride: int = 1
    ):
        """
        Args:
            data: Input DataFrame
            feature_cols: List of feature column names
            target_col: Target column name
            seq_length: Length of input sequence
            forecast_horizon: Number of steps to forecast
            stride: Stride for sliding window
        """
        self.data = data
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.seq_length = seq_length
        self.forecast_horizon = forecast_horizon
        self.stride = stride

        self.features = data[feature_cols].values
        self.targets = data[target_col].values

        # Calculate valid indices
        self.indices = list(range(
            0,
            len(data) - seq_length - forecast_horizon + 1,
            stride
        ))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start_idx = self.indices[idx]

        X = self.features[start_idx:start_idx + self.seq_length]
        y = self.targets[start_idx + self.seq_length:start_idx + self.seq_length + self.forecast_horizon]

        return torch.FloatTensor(X), torch.FloatTensor(y)
