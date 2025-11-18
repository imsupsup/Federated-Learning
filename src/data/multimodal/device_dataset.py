"""
Device-based Dataset for Federated Learning
Each device has its own local data
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

from .preprocessor import MultiModalPreprocessor
from .windowing import create_sequences_multimodal

logger = logging.getLogger(__name__)


class DeviceDataset(Dataset):
    """단일 Device의 데이터셋"""

    def __init__(
        self,
        device_id: str,
        X_dict: Dict[str, np.ndarray],
        y: np.ndarray
    ):
        """
        Args:
            device_id: Device 고유 ID
            X_dict: Modality별 입력 딕셔너리
            y: 타겟 데이터
        """
        self.device_id = device_id
        self.X_dict = X_dict
        self.y = y

        # 샘플 수 확인
        self.num_samples = y.shape[0]

        # 모든 modality가 같은 샘플 수를 가지는지 확인
        for modality, X in X_dict.items():
            assert X.shape[0] == self.num_samples, \
                f"Modality '{modality}' has {X.shape[0]} samples, expected {self.num_samples}"

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Returns:
            (modality별 입력 텐서 딕셔너리, 타겟 텐서)
        """
        X_batch = {
            modality: torch.FloatTensor(X[idx])
            for modality, X in self.X_dict.items()
        }

        y_batch = torch.FloatTensor(self.y[idx])

        return X_batch, y_batch

    def get_modalities(self) -> List[str]:
        """사용 가능한 modality 리스트 반환"""
        return list(self.X_dict.keys())

    def get_feature_dims(self) -> Dict[str, int]:
        """각 modality의 특징 차원 반환"""
        return {
            modality: X.shape[-1] if X.ndim > 1 else 1
            for modality, X in self.X_dict.items()
        }

    def get_sequence_length(self, modality: str) -> int:
        """특정 modality의 시퀀스 길이 반환"""
        if modality in self.X_dict:
            return self.X_dict[modality].shape[1] if self.X_dict[modality].ndim > 2 else self.X_dict[modality].shape[1]
        return 0


class MultiDeviceDataManager:
    """여러 Device의 데이터를 관리"""

    def __init__(
        self,
        data_dir: str,
        device_configs: List[Dict],
        input_window: int = 168,
        output_window: int = 24,
        device_type: str = "WT"
    ):
        """
        Args:
            data_dir: 데이터 디렉토리
            device_configs: Device 설정 리스트 [{'id': ..., 'name': ..., 'type': ...}]
            input_window: 입력 윈도우 크기 (시간 단위)
            output_window: 출력 윈도우 크기 (시간 단위)
            device_type: Device 타입 ("WT" or "PV")
        """
        self.data_dir = Path(data_dir)
        self.device_configs = device_configs
        self.input_window = input_window
        self.output_window = output_window
        self.device_type = device_type

        self.preprocessor = MultiModalPreprocessor(device_type=device_type)

        self.device_datasets: Dict[str, DeviceDataset] = {}
        self.device_info: Dict[str, Dict] = {}

        logger.info(
            f"MultiDeviceDataManager initialized: "
            f"{len(device_configs)} devices, "
            f"input_window={input_window}, "
            f"output_window={output_window}"
        )

    def load_device_data(
        self,
        device_id: str,
        weather_file: Optional[str] = None,
        generation_file: Optional[str] = None,
        capacity: Optional[float] = None
    ) -> Optional[DeviceDataset]:
        """단일 Device의 데이터 로드

        Args:
            device_id: Device ID
            weather_file: 기상 데이터 파일 경로
            generation_file: 발전량 데이터 파일 경로
            capacity: 설비 용량

        Returns:
            DeviceDataset 또는 None (실패 시)
        """
        try:
            logger.info(f"Loading data for device {device_id}")

            modality_data = {}

            # 기상 데이터 로드
            if weather_file and Path(weather_file).exists():
                weather_df = pd.read_csv(weather_file, index_col=0, parse_dates=True)
                weather_df = self.preprocessor.handle_missing_values(weather_df)
                weather_df = self.preprocessor.remove_unique_columns(weather_df)
                modality_data['weather'] = weather_df
                logger.info(f"Loaded weather data: shape={weather_df.shape}")

            # 발전량 데이터 로드
            if generation_file and Path(generation_file).exists():
                gen_df = pd.read_csv(generation_file, index_col=0, parse_dates=True)

                # 정규화
                if capacity is not None:
                    gen_df = self.preprocessor.normalize_generation(gen_df, capacity)

                gen_df = self.preprocessor.handle_missing_values(gen_df)
                modality_data['generation'] = gen_df
                logger.info(f"Loaded generation data: shape={gen_df.shape}")

                # 타겟 데이터로 사용
                target_df = gen_df[['power']] if 'power' in gen_df.columns else gen_df

            else:
                logger.error(f"Generation file not found for device {device_id}")
                return None

            # 데이터가 없으면 스킵
            if not modality_data:
                logger.warning(f"No data loaded for device {device_id}")
                return None

            # Multi-modal 시퀀스 생성
            X_dict, y = create_sequences_multimodal(
                modality_data=modality_data,
                target_data=target_df,
                input_window=self.input_window,
                output_window=self.output_window
            )

            # Dataset 생성
            dataset = DeviceDataset(
                device_id=device_id,
                X_dict=X_dict,
                y=y
            )

            # 저장
            self.device_datasets[device_id] = dataset
            self.device_info[device_id] = {
                'modalities': dataset.get_modalities(),
                'feature_dims': dataset.get_feature_dims(),
                'num_samples': len(dataset)
            }

            logger.info(
                f"Device {device_id}: "
                f"{len(dataset)} samples, "
                f"modalities={dataset.get_modalities()}"
            )

            return dataset

        except Exception as e:
            logger.error(f"Failed to load data for device {device_id}: {e}")
            return None

    def load_all_devices(
        self,
        data_mapping: Dict[str, Dict[str, str]]
    ) -> int:
        """모든 Device의 데이터 로드

        Args:
            data_mapping: {device_id: {'weather': path, 'generation': path, 'capacity': value}}

        Returns:
            성공적으로 로드된 device 수
        """
        success_count = 0

        for device_id, paths in data_mapping.items():
            dataset = self.load_device_data(
                device_id=device_id,
                weather_file=paths.get('weather'),
                generation_file=paths.get('generation'),
                capacity=paths.get('capacity')
            )

            if dataset is not None:
                success_count += 1

        logger.info(
            f"Loaded {success_count}/{len(data_mapping)} devices successfully"
        )

        return success_count

    def get_device_dataset(self, device_id: str) -> Optional[DeviceDataset]:
        """특정 Device의 dataset 반환"""
        return self.device_datasets.get(device_id)

    def get_all_device_ids(self) -> List[str]:
        """로드된 모든 Device ID 리스트"""
        return list(self.device_datasets.keys())

    def get_device_info(self, device_id: str) -> Optional[Dict]:
        """Device 정보 반환"""
        return self.device_info.get(device_id)

    def get_total_samples(self) -> int:
        """전체 샘플 수"""
        return sum(len(ds) for ds in self.device_datasets.values())

    def split_train_val_test(
        self,
        device_id: str,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ) -> Tuple[DeviceDataset, DeviceDataset, DeviceDataset]:
        """Device 데이터를 train/val/test로 분할

        Args:
            device_id: Device ID
            train_ratio: 학습 비율
            val_ratio: 검증 비율
            test_ratio: 테스트 비율

        Returns:
            (train_dataset, val_dataset, test_dataset)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

        dataset = self.device_datasets[device_id]
        n = len(dataset)

        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        # Split indices
        train_X_dict = {k: v[:train_end] for k, v in dataset.X_dict.items()}
        val_X_dict = {k: v[train_end:val_end] for k, v in dataset.X_dict.items()}
        test_X_dict = {k: v[val_end:] for k, v in dataset.X_dict.items()}

        train_y = dataset.y[:train_end]
        val_y = dataset.y[train_end:val_end]
        test_y = dataset.y[val_end:]

        # Create new datasets
        train_ds = DeviceDataset(device_id, train_X_dict, train_y)
        val_ds = DeviceDataset(device_id, val_X_dict, val_y)
        test_ds = DeviceDataset(device_id, test_X_dict, test_y)

        logger.info(
            f"Split device {device_id}: "
            f"train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}"
        )

        return train_ds, val_ds, test_ds
