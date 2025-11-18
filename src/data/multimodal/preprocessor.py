"""
Multi-modal data preprocessing
Adapted from multi-modal-forecast repository
"""

import pandas as pd
import numpy as np
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class MultiModalPreprocessor:
    """Multi-modal 데이터 전처리"""

    def __init__(self, device_type: str = "WT"):
        """
        Args:
            device_type: "PV" 또는 "WT"
        """
        self.device_type = device_type
        logger.info(f"MultiModalPreprocessor initialized for device_type={device_type}")

    def normalize_generation(
        self,
        gen_data: pd.DataFrame,
        capacity: float,
        power_column: str = 'power'
    ) -> pd.DataFrame:
        """발전량 정규화

        Args:
            gen_data: 발전량 데이터
            capacity: 설비 용량
            power_column: 발전량 컬럼명

        Returns:
            정규화된 발전량 데이터
        """
        logger.info(f"Normalizing generation data with capacity={capacity}")

        gen_data = gen_data.copy()

        # PV의 경우 낮 시간대 0값을 NaN으로 처리
        if self.device_type == "PV" and power_column in gen_data.columns:
            try:
                mask = gen_data.between_time("11:00", "15:00").query(f"{power_column} == 0.0").index
                gen_data.loc[mask, power_column] = None
                logger.info(f"PV: Set {len(mask)} zeros (11:00-15:00) to NaN")
            except:
                pass  # DatetimeIndex가 아닌 경우 스킵

        # 정규화
        if power_column in gen_data.columns:
            gen_data[power_column] = gen_data[power_column] / capacity
            # 0 ~ 1.0 범위로 clip
            gen_data[power_column] = gen_data[power_column].clip(lower=0, upper=1.0)

        logger.info("Generation normalization completed")
        return gen_data

    def handle_missing_values(
        self,
        data: pd.DataFrame,
        method: str = 'interpolate'
    ) -> pd.DataFrame:
        """결측치 처리

        Args:
            data: 입력 데이터
            method: 처리 방법 ('interpolate', 'ffill', 'zero')

        Returns:
            결측치가 처리된 데이터
        """
        data = data.copy()

        if method == 'interpolate':
            data = data.interpolate(method='linear', limit_direction='both')
            data = data.fillna(0.0)  # 남은 NaN은 0으로
        elif method == 'ffill':
            data = data.fillna(method='ffill').fillna(0.0)
        elif method == 'zero':
            data = data.fillna(0.0)
        else:
            raise ValueError(f"Unknown method: {method}")

        return data

    def remove_unique_columns(
        self,
        data: pd.DataFrame
    ) -> pd.DataFrame:
        """값이 1개 이하인 컬럼 제거

        Args:
            data: 입력 데이터프레임

        Returns:
            unique 컬럼이 제거된 데이터프레임
        """
        unique_cols = data.columns[data.nunique() <= 1].tolist()
        if unique_cols:
            logger.info(f"Removing unique columns (nunique <= 1): {unique_cols}")
            data = data.drop(columns=unique_cols)
        return data

    def scale_features(
        self,
        data: pd.DataFrame,
        feature_range: tuple = (0, 1)
    ) -> tuple[pd.DataFrame, dict]:
        """특징 스케일링 (MinMax)

        Args:
            data: 입력 데이터
            feature_range: 스케일 범위

        Returns:
            (스케일된 데이터, scaler 정보)
        """
        from sklearn.preprocessing import MinMaxScaler

        scaler = MinMaxScaler(feature_range=feature_range)

        # Fit and transform
        scaled_values = scaler.fit_transform(data)
        scaled_df = pd.DataFrame(
            scaled_values,
            columns=data.columns,
            index=data.index
        )

        # Scaler 정보 저장
        scaler_info = {
            'min': scaler.data_min_,
            'max': scaler.data_max_,
            'feature_names': data.columns.tolist()
        }

        logger.info(f"Features scaled: {data.shape}")
        return scaled_df, scaler_info

    def apply_scaler(
        self,
        data: pd.DataFrame,
        scaler_info: dict
    ) -> pd.DataFrame:
        """저장된 scaler 정보를 사용해 변환

        Args:
            data: 입력 데이터
            scaler_info: scale 정보

        Returns:
            스케일된 데이터
        """
        from sklearn.preprocessing import MinMaxScaler

        scaler = MinMaxScaler()
        scaler.data_min_ = scaler_info['min']
        scaler.data_max_ = scaler_info['max']
        scaler.feature_names_in_ = np.array(scaler_info['feature_names'])
        scaler.n_features_in_ = len(scaler_info['feature_names'])
        scaler.data_range_ = scaler.data_max_ - scaler.data_min_
        scaler.scale_ = 1.0 / scaler.data_range_
        scaler.min_ = -scaler.data_min_ / scaler.data_range_

        scaled_values = scaler.transform(data)
        scaled_df = pd.DataFrame(
            scaled_values,
            columns=data.columns,
            index=data.index
        )

        return scaled_df

    def add_time_features(
        self,
        data: pd.DataFrame
    ) -> pd.DataFrame:
        """시간 특징 추가

        Args:
            data: DatetimeIndex를 가진 데이터

        Returns:
            시간 특징이 추가된 데이터
        """
        if not isinstance(data.index, pd.DatetimeIndex):
            logger.warning("Index is not DatetimeIndex, skipping time features")
            return data

        data = data.copy()

        # 기본 시간 특징
        data['hour'] = data.index.hour
        data['dayofweek'] = data.index.dayofweek
        data['month'] = data.index.month
        data['dayofyear'] = data.index.dayofyear

        # 순환 인코딩
        data['hour_sin'] = np.sin(2 * np.pi * data['hour'] / 24)
        data['hour_cos'] = np.cos(2 * np.pi * data['hour'] / 24)
        data['dow_sin'] = np.sin(2 * np.pi * data['dayofweek'] / 7)
        data['dow_cos'] = np.cos(2 * np.pi * data['dayofweek'] / 7)
        data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
        data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)

        return data

    def prepare_multimodal_features(
        self,
        weather_data: pd.DataFrame,
        generation_data: Optional[pd.DataFrame] = None,
        capacity: Optional[float] = None
    ) -> dict:
        """Multi-modal 특징 준비

        Args:
            weather_data: 기상 데이터
            generation_data: 발전량 데이터
            capacity: 설비 용량

        Returns:
            모달리티별 특징 딕셔너리
        """
        features = {}

        # 기상 데이터 전처리
        if weather_data is not None and not weather_data.empty:
            weather_data = self.handle_missing_values(weather_data)
            weather_data = self.remove_unique_columns(weather_data)
            features['weather'] = weather_data

        # 발전량 데이터 전처리
        if generation_data is not None and not generation_data.empty:
            if capacity is not None:
                generation_data = self.normalize_generation(generation_data, capacity)
            generation_data = self.handle_missing_values(generation_data)
            features['generation'] = generation_data

        return features
