# Device-based Federated Learning

풍력발전기(WT) 또는 태양광(PV) device별로 Federated Learning을 수행하는 시스템입니다.

## 개요

이 시스템은 `multi-modal-forecast` 레포지토리의 데이터 로딩 모듈을 통합하여, 각 발전 device를 하나의 federated client로 취급합니다. 각 device는 자신의 로컬 데이터(기상 데이터, 발전 이력 등)를 유지하면서, 모델 파라미터만 중앙 서버와 공유합니다.

## 주요 특징

### 1. Multi-modal 데이터 처리

각 device는 다양한 modality의 데이터를 가집니다:

- **Weather (기상 데이터)**:
  - ECMWF, LDAPS, WRF 등 다양한 기상 모델 데이터
  - 온도, 풍속, 습도 등

- **Generation History (발전 이력)**:
  - 과거 발전량 데이터
  - 정규화된 값 (0-1 범위)

### 2. Device-specific Client

각 device는 독립적인 federated client:

- 로컬 데이터로 학습
- 모델 파라미터만 서버와 공유
- 데이터는 device에 남음 (프라이버시 보호)

### 3. Multi-modal LSTM 모델

- **MultiModalLSTMForecaster**: 각 modality를 별도로 인코딩 후 융합
  - Fusion 방법: concat, mean, attention

- **SimpleMultiModalLSTM**: 모든 modality를 concatenate하여 처리

## 프로젝트 구조

```
Federated-Learning/
├── src/
│   ├── data/
│   │   └── multimodal/          # Multi-modal 데이터 처리
│   │       ├── preprocessor.py  # 데이터 전처리
│   │       ├── windowing.py     # 시계열 윈도우 생성
│   │       └── device_dataset.py # Device별 Dataset
│   └── models/
│       └── multimodal_lstm.py   # Multi-modal LSTM 모델
├── config/
│   ├── devices.yaml             # Device 설정
│   └── config_device_fl.yaml    # FL 설정
└── train_device_federated.py    # 학습 스크립트
```

## 사용 방법

### 1. 설정 파일 수정

#### devices.yaml

각 device의 정보를 정의:

```yaml
devices:
  - id: "device-uuid-1"
    name: "풍력발전기 1"
    type: "WT"
    capacity: 20000  # kW

  - id: "device-uuid-2"
    name: "풍력발전기 2"
    type: "WT"
    capacity: 30000
```

#### config_device_fl.yaml

Federated Learning 설정:

```yaml
data:
  data_dir: "data/devices"
  device_type: "WT"
  seq_length: 168  # 7일
  forecast_horizon: 24  # 24시간

model:
  type: "multimodal"
  fusion_method: "concat"

federated:
  num_rounds: 50
  client_fraction: 1.0
  local_epochs: 5
```

### 2. 데이터 준비

각 device의 데이터를 다음 구조로 준비:

```
data/devices/
├── device-uuid-1/
│   ├── weather.csv       # 기상 데이터
│   └── generation.csv    # 발전량 데이터
├── device-uuid-2/
│   ├── weather.csv
│   └── generation.csv
...
```

**CSV 형식**:

weather.csv:
```csv
datetime,temperature,wind_speed,humidity,...
2023-01-01 00:00:00,15.2,8.5,65.3,...
2023-01-01 01:00:00,14.8,9.2,66.1,...
```

generation.csv:
```csv
datetime,power
2023-01-01 00:00:00,12500.5
2023-01-01 01:00:00,13200.3
```

### 3. 학습 실행

```bash
# 기본 설정으로 학습
python train_device_federated.py

# 커스텀 설정 사용
python train_device_federated.py --config config/my_device_fl.yaml

# CPU 사용
python train_device_federated.py --device cpu

# 특정 시드
python train_device_federated.py --seed 123
```

### 4. 더미 데이터로 테스트

실제 데이터가 없는 경우, 스크립트가 자동으로 더미 데이터를 생성하여 시스템을 테스트할 수 있습니다:

```bash
python train_device_federated.py
```

시스템이 데이터를 찾지 못하면 자동으로 3개의 device에 대한 더미 데이터를 생성합니다.

## Multi-modal 데이터 전처리

### DataPreprocessor

```python
from src.data.multimodal import MultiModalPreprocessor

preprocessor = MultiModalPreprocessor(device_type="WT")

# 발전량 정규화
gen_data = preprocessor.normalize_generation(
    gen_data=raw_generation,
    capacity=20000  # kW
)

# 결측치 처리
gen_data = preprocessor.handle_missing_values(
    gen_data,
    method='interpolate'  # 'interpolate', 'ffill', 'zero'
)
```

### Sliding Window

```python
from src.data.multimodal import create_sequences_multimodal

X_dict, y = create_sequences_multimodal(
    modality_data={
        'weather': weather_df,
        'generation': generation_df
    },
    target_data=target_df,
    input_window=168,  # 7 days
    output_window=24   # 24 hours
)
```

## 모델 아키텍처

### MultiModalLSTMForecaster

```
Input: {
  'weather': (batch, 168, weather_features),
  'generation': (batch, 168, 1)
}
    ↓
[Weather Encoder (LSTM)]  [Generation Encoder (LSTM)]
    ↓                              ↓
[hidden_size=64]           [hidden_size=64]
    ↓                              ↓
        [Fusion: concat/mean/attention]
                    ↓
            [FC Layers]
                    ↓
          Output: (batch, 24)
```

### SimpleMultiModalLSTM

```
Input: Concatenate all modalities
    ↓
[Shared LSTM]
    ↓
[FC Layers]
    ↓
Output: (batch, 24)
```

## Federated Learning 프로세스

1. **초기화**: 서버가 글로벌 모델 초기화
2. **Device 선택**: 라운드마다 일부 device 선택 (client_fraction)
3. **모델 배포**: 선택된 device에 글로벌 모델 전송
4. **로컬 학습**: 각 device가 자신의 데이터로 local_epochs만큼 학습
5. **집계**: 서버가 모든 device의 모델을 집계 (FedAvg)
6. **반복**: 2-5 단계를 num_rounds만큼 반복

## 평가 메트릭

- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error

## Device 정보

현재 설정된 devices (config/devices.yaml):

- 금성산풍력발전 (20MW)
- 금성풍력발전 (20MW)
- 김녕풍력 (15MW)
- 성산풍력Ⅰ (20MW)
- 양양만월산풍력 #1 (30MW)
- 양양만월산풍력 #2 (30MW)
- 양양풍력 2호기 (10MW)
- 영광풍력_육상 (20MW)
- 영광풍력_해상1 (30MW)
- 영광풍력_해상2 (30MW)

총 10개 device (필요 시 나머지 14개 추가 가능)

## 출력 예시

```
============================================================
Device-based Federated Learning Experiment
============================================================
Loaded 10 device configurations
Initializing MultiDeviceDataManager...
Loading device data...

Created client for device 3f3e8443-00a8-47f5-880e-1dfe43024cf5: train_samples=450
Created client for device ea6c0bf4-b815-4ea8-8914-cba074f477a4: train_samples=480
...
Created 10 federated clients

============================================================
Round 1/50
============================================================
Training - Average Loss: 0.3456
Devices participated: 10

============================================================
Round 2/50
============================================================
Training - Average Loss: 0.2987
Devices participated: 10
Saved best model (loss: 0.2987)

...

============================================================
Device-based Federated Training Complete!
============================================================
Best training loss: 0.1234
Total devices: 10
```

## 고급 설정

### Fusion 방법 변경

```yaml
model:
  fusion_method: "attention"  # concat, mean, attention
```

### FedProx 사용

```yaml
federated:
  aggregation_strategy: "fedprox"
  proximal_mu: 0.01
```

### 배치 크기 및 학습률 조정

```yaml
data:
  batch_size: 64

training:
  learning_rate: 0.0005
```

## 문제 해결

### 메모리 부족

```yaml
data:
  batch_size: 16  # 배치 크기 줄이기

model:
  hidden_size: 32  # 모델 크기 줄이기
```

### 데이터 로딩 실패

- CSV 파일 경로 확인
- datetime 컬럼이 올바른지 확인
- 결측치가 너무 많지 않은지 확인

## 참고

이 시스템은 다음 레포지토리를 기반으로 합니다:

- **Original**: `imsupsup/Federated-Learning`
- **Data modules**: `imsupsup/multi-modal-forecast` (exp_branch)

---

**Built for privacy-preserving wind power forecasting** 🌬️⚡
