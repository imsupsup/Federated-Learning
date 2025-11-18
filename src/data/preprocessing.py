"""
Data preprocessing utilities
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler, MinMaxScaler
from typing import Tuple, List, Optional
import os


class DataPreprocessor:
    """
    Handles data preprocessing for load forecasting
    """

    def __init__(self, scaler_type: str = 'robust'):
        """
        Args:
            scaler_type: Type of scaler ('robust', 'minmax', or 'standard')
        """
        self.scaler_type = scaler_type
        self.feature_scaler = None
        self.target_scaler = None

        if scaler_type == 'robust':
            from sklearn.preprocessing import RobustScaler
            self.feature_scaler = RobustScaler()
            self.target_scaler = RobustScaler()
        elif scaler_type == 'minmax':
            self.feature_scaler = MinMaxScaler()
            self.target_scaler = MinMaxScaler()
        else:
            from sklearn.preprocessing import StandardScaler
            self.feature_scaler = StandardScaler()
            self.target_scaler = StandardScaler()

    def load_household_data(self, file_path: str) -> pd.DataFrame:
        """
        Load and parse household data from CSV

        Args:
            file_path: Path to CSV file

        Returns:
            DataFrame with parsed datetime and sorted by time
        """
        df = pd.read_csv(file_path)

        # Parse datetime if exists
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'])
            df = df.sort_values('datetime').reset_index(drop=True)

        return df

    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add time-based features

        Args:
            df: DataFrame with 'datetime' column

        Returns:
            DataFrame with additional time features
        """
        if 'datetime' not in df.columns:
            return df

        df = df.copy()
        df['year'] = df['datetime'].dt.year
        df['month'] = df['datetime'].dt.month
        df['day'] = df['datetime'].dt.day
        df['hour'] = df['datetime'].dt.hour
        df['minute'] = df['datetime'].dt.minute
        df['dayofweek'] = df['datetime'].dt.dayofweek
        df['dayofyear'] = df['datetime'].dt.dayofyear
        df['week'] = df['datetime'].dt.isocalendar().week

        # Cyclical encoding for hour
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

        # Cyclical encoding for day of week
        df['dow_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)

        # Cyclical encoding for month
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        return df

    def handle_missing_values(self, df: pd.DataFrame, method: str = 'interpolate') -> pd.DataFrame:
        """
        Handle missing values in the dataset

        Args:
            df: Input DataFrame
            method: Method to handle missing values ('interpolate', 'ffill', 'drop')

        Returns:
            DataFrame with handled missing values
        """
        df = df.copy()

        if method == 'interpolate':
            # Use linear interpolation for numerical columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].interpolate(method='linear', limit_direction='both')
        elif method == 'ffill':
            df = df.fillna(method='ffill')
        elif method == 'drop':
            df = df.dropna()

        return df

    def remove_outliers(self, df: pd.DataFrame, column: str, threshold: float = 3.0) -> pd.DataFrame:
        """
        Remove outliers using z-score method

        Args:
            df: Input DataFrame
            column: Column name to check for outliers
            threshold: Z-score threshold

        Returns:
            DataFrame with outliers removed
        """
        if column not in df.columns:
            return df

        df = df.copy()
        z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
        df = df[z_scores < threshold]

        return df

    def prepare_features(self, df: pd.DataFrame, feature_columns: List[str]) -> np.ndarray:
        """
        Prepare and scale features

        Args:
            df: Input DataFrame
            feature_columns: List of feature column names

        Returns:
            Scaled feature array
        """
        features = df[feature_columns].values

        if self.feature_scaler is not None:
            features = self.feature_scaler.fit_transform(features)

        return features

    def prepare_target(self, df: pd.DataFrame, target_column: str = 'active_power') -> np.ndarray:
        """
        Prepare and scale target variable

        Args:
            df: Input DataFrame
            target_column: Name of target column

        Returns:
            Scaled target array
        """
        target = df[[target_column]].values

        if self.target_scaler is not None:
            target = self.target_scaler.fit_transform(target)

        return target.flatten()

    def inverse_transform_target(self, scaled_values: np.ndarray) -> np.ndarray:
        """
        Inverse transform scaled target values back to original scale

        Args:
            scaled_values: Scaled values

        Returns:
            Original scale values
        """
        if self.target_scaler is not None:
            if scaled_values.ndim == 1:
                scaled_values = scaled_values.reshape(-1, 1)
            return self.target_scaler.inverse_transform(scaled_values).flatten()
        return scaled_values

    def split_train_val_test(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets

        Args:
            df: Input DataFrame
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set
            test_ratio: Ratio for test set

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"

        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()

        return train_df, val_df, test_df

    def get_feature_columns(self, df: pd.DataFrame, exclude: Optional[List[str]] = None) -> List[str]:
        """
        Get list of feature columns, excluding specified columns

        Args:
            df: Input DataFrame
            exclude: List of columns to exclude

        Returns:
            List of feature column names
        """
        if exclude is None:
            exclude = ['datetime', 'active_power', 'user', 'local', 'contract_type']

        feature_cols = [col for col in df.columns if col not in exclude]

        return feature_cols
