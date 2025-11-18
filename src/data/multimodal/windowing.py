"""
Sliding window creation for time series data
Adapted from multi-modal-forecast repository
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


def create_sliding_windows(
    df_feature_data: pd.DataFrame,
    window_size: int
) -> np.ndarray:
    """슬라이딩 윈도우 생성

    Args:
        df_feature_data: Feature 데이터 (time x features)
        window_size: 윈도우 크기

    Returns:
        3D array (samples, window_size, features)
    """
    if len(df_feature_data) < window_size:
        raise ValueError(
            f"Data length ({len(df_feature_data)}) < window_size ({window_size})"
        )

    windows = np.lib.stride_tricks.sliding_window_view(
        df_feature_data.values,
        window_shape=(window_size, df_feature_data.shape[1])
    )[:, 0, :, :]

    logger.debug(f"Created sliding windows: shape={windows.shape}")
    return windows


def create_solar_sliding_windows(
    df_feature_data: pd.DataFrame,
    window_size: int
) -> np.ndarray:
    """Solar/Gen 데이터용 슬라이딩 윈도우 생성

    Args:
        df_feature_data: Feature 데이터
        window_size: 윈도우 크기

    Returns:
        2D or 3D array
    """
    if len(df_feature_data) < window_size:
        raise ValueError(
            f"Data length ({len(df_feature_data)}) < window_size ({window_size})"
        )

    np_windows = np.lib.stride_tricks.sliding_window_view(
        df_feature_data.values,
        window_shape=(window_size,),
        axis=0
    )

    logger.debug(f"Created solar sliding windows: shape={np_windows.shape}")
    return np_windows


def create_sequences_multimodal(
    modality_data: dict[str, pd.DataFrame],
    target_data: pd.DataFrame,
    input_window: int,
    output_window: int,
    stride: int = 1
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Multi-modal 시퀀스 생성

    Args:
        modality_data: {'weather': df, 'generation': df, ...}
        target_data: 타겟 데이터
        input_window: 입력 윈도우 크기
        output_window: 출력 윈도우 크기
        stride: 슬라이딩 stride

    Returns:
        (modality별 입력 딕셔너리, 타겟 배열)
    """
    # 가장 짧은 데이터 길이 찾기
    min_length = min(len(df) for df in modality_data.values())
    min_length = min(min_length, len(target_data))

    # 시퀀스 개수 계산
    num_sequences = (min_length - input_window - output_window) // stride + 1

    if num_sequences <= 0:
        raise ValueError(
            f"Not enough data to create sequences. "
            f"min_length={min_length}, "
            f"required={input_window + output_window}"
        )

    logger.info(f"Creating {num_sequences} sequences")

    # 각 modality별로 시퀀스 생성
    X_dict = {}

    for modality_name, df in modality_data.items():
        # 데이터 길이 맞추기
        df_aligned = df.iloc[:min_length]

        # 슬라이딩 윈도우 생성
        sequences = []
        for i in range(0, num_sequences * stride, stride):
            seq = df_aligned.iloc[i:i + input_window].values
            sequences.append(seq)

        X_dict[modality_name] = np.array(sequences)
        logger.debug(
            f"Modality '{modality_name}': shape={X_dict[modality_name].shape}"
        )

    # 타겟 시퀀스 생성
    target_aligned = target_data.iloc[:min_length]
    y_sequences = []

    for i in range(0, num_sequences * stride, stride):
        target_seq = target_aligned.iloc[
            i + input_window:i + input_window + output_window
        ].values
        y_sequences.append(target_seq)

    y = np.array(y_sequences)

    logger.info(f"Created multimodal sequences: X keys={list(X_dict.keys())}, y shape={y.shape}")

    return X_dict, y


def trim_dataframe(
    df: pd.DataFrame,
    trim_start: int = 0,
    trim_end: int = 0
) -> pd.DataFrame:
    """DataFrame의 앞뒤 특정 행 제거

    Args:
        df: 입력 데이터프레임
        trim_start: 앞에서 제거할 행 개수
        trim_end: 뒤에서 제거할 행 개수

    Returns:
        trimmed DataFrame
    """
    start = trim_start or None
    end = -trim_end if trim_end > 0 else None
    return df.iloc[start:end]


def check_first_dim_equal(*arrays: np.ndarray) -> bool:
    """여러 배열의 첫 번째 차원 크기가 같은지 확인

    Args:
        *arrays: 확인할 배열들

    Returns:
        모두 같으면 True
    """
    first_dim_sizes = [arr.shape[0] for arr in arrays]
    return len(set(first_dim_sizes)) == 1
