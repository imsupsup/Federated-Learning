# Federated Learning for Electricity Load Forecasting

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-ee4c2c.svg)](https://pytorch.org/)

> **데이터 프라이버시를 지키는 연합학습 기반 수용가 부하 예측 서비스**
>
> NICE Team - 본선진출 프로젝트

완벽하게 구현된 Federated Learning 시스템으로, 여러 가구의 전력 소비 데이터를 중앙 서버로 수집하지 않고도 정확한 부하 예측 모델을 학습할 수 있습니다.

---

## 📋 목차

- [프로젝트 개요](#프로젝트-개요)
- [주요 기능](#주요-기능)
- [시스템 아키텍처](#시스템-아키텍처)
- [설치 방법](#설치-방법)
- [사용 방법](#사용-방법)
- [프로젝트 구조](#프로젝트-구조)
- [설정](#설정)
- [평가 지표](#평가-지표)
- [팀원](#팀원)
- [참고 자료](#참고-자료)

---

## 🎯 프로젝트 개요

### 문제 정의

전력 수요 예측은 전력망 운영과 에너지 관리에 필수적이지만, 개별 가구의 전력 사용 데이터는 민감한 개인정보를 포함할 수 있습니다. 기존의 중앙집중식 학습 방식은 모든 데이터를 중앙 서버로 수집해야 하므로 프라이버시 문제가 발생합니다.

### 솔루션

**Federated Learning (연합학습)** 을 통해:
- 각 가구의 데이터를 로컬에 보관
- 모델 파라미터만 중앙 서버와 공유
- 데이터 프라이버시를 보호하면서 정확한 예측 모델 학습

### 데이터셋

- **지역**: 인천 (IC), 나주 (NJ)
- **가구 수**: 40+ 가구
- **기간**: 2017-2018년
- **해상도**: 15분 간격
- **특징**:
  - 기상 데이터: 강수량, 온도, 풍속, 습도
  - 시간 특징: 시간, 요일, 월, 공휴일
  - 타겟: 유효 전력 (active_power)

---

## ✨ 주요 기능

### 1. 완전한 Federated Learning 구현

- **FedAvg**: McMahan et al. (2017)의 Federated Averaging
- **FedProx**: Li et al. (2020)의 Proximal 정규화 기법
- **FedAdam**: 적응형 학습률을 사용하는 서버 최적화

### 2. LSTM 기반 시계열 예측

- **단방향 LSTM**: 기본 시계열 모델링
- **양방향 LSTM (BiLSTM)**: 개선된 성능을 위한 양방향 학습
- **Multi-step Forecasting**: 24시간 앞 예측 (24-hour ahead)

### 3. 데이터 전처리 파이프라인

- 결측치 처리 (보간, Forward Fill)
- 이상치 제거 (Z-score 기반)
- 시간 특징 엔지니어링
  - 순환 인코딩 (Cyclical encoding)
  - 요일, 월, 시간의 sin/cos 변환
- 다양한 스케일러 지원 (RobustScaler, MinMaxScaler, StandardScaler)

### 4. 체계적인 프로젝트 구조

```
src/
├── models/          # LSTM 모델 정의
├── data/            # 데이터 로더 및 전처리
├── federated/       # FL 클라이언트, 서버, 집계
└── utils/           # 메트릭, 로깅, 설정
```

### 5. 설정 기반 실험 관리

- YAML 기반 설정 파일
- 명령줄 인자를 통한 설정 오버라이드
- 재현 가능한 실험 (시드 고정)

### 6. 포괄적인 평가

- RMSE, MAE, MAPE, R², SMAPE
- 가구별 성능 평가
- 학습 곡선 추적
- 조기 종료 (Early Stopping)

---

## 🏗️ 시스템 아키텍처

```
┌─────────────────────────────────────────────────────────┐
│                   Federated Server                       │
│  - Global Model Management                               │
│  - Model Aggregation (FedAvg/FedProx/FedAdam)           │
│  - Validation & Evaluation                               │
└───────────────┬─────────────────────────────────────────┘
                │
        ┌───────┴───────┐
        │               │
┌───────▼──────┐ ┌─────▼────────┐ ┌──────────────┐
│  Client 1    │ │  Client 2    │ │  Client N    │
│  (Household) │ │  (Household) │ │  (Household) │
│              │ │              │ │              │
│ - Local Data │ │ - Local Data │ │ - Local Data │
│ - Local      │ │ - Local      │ │ - Local      │
│   Training   │ │   Training   │ │   Training   │
│ - LSTM Model │ │ - LSTM Model │ │ - LSTM Model │
└──────────────┘ └──────────────┘ └──────────────┘
```

### 학습 프로세스

1. **초기화**: 서버가 글로벌 모델 초기화
2. **배포**: 클라이언트에게 모델 파라미터 전송
3. **로컬 학습**: 각 클라이언트가 자신의 데이터로 학습
4. **업로드**: 업데이트된 모델 파라미터를 서버로 전송
5. **집계**: 서버가 모든 클라이언트의 파라미터를 집계
6. **반복**: 2-5 단계를 지정된 라운드만큼 반복

---

## 📦 설치 방법

### 1. 저장소 클론

```bash
git clone https://github.com/imsupsup/Federated-Learning.git
cd Federated-Learning
```

### 2. 가상환경 생성 (권장)

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 또는
venv\Scripts\activate  # Windows
```

### 3. 의존성 설치

```bash
pip install -r requirements.txt
```

### 4. 패키지 설치 (선택사항)

```bash
pip install -e .
```

---

## 🚀 사용 방법

### 1. 기본 학습

```bash
python train_federated.py
```

기본 설정 (`config/config.yaml`)을 사용하여 학습을 시작합니다.

### 2. 커스텀 설정으로 학습

```bash
python train_federated.py --config config/my_config.yaml
```

### 3. 명령줄 인자 사용

```bash
# CPU에서 학습
python train_federated.py --device cpu

# 특정 시드 사용
python train_federated.py --seed 123

# 둘 다 사용
python train_federated.py --device cuda --seed 42
```

### 4. 모델 평가

```bash
# 전체 테스트 세트 평가
python evaluate.py --model checkpoints/best_model.pt

# 가구별 성능 평가
python evaluate.py --model checkpoints/best_model.pt --per-household

# CPU에서 평가
python evaluate.py --model checkpoints/best_model.pt --device cpu
```

---

## 📁 프로젝트 구조

```
Federated-Learning/
├── config/
│   └── config.yaml              # 메인 설정 파일
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── lstm_model.py        # LSTM & BiLSTM 모델
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py           # PyTorch Dataset 클래스
│   │   └── preprocessing.py     # 데이터 전처리 유틸
│   ├── federated/
│   │   ├── __init__.py
│   │   ├── client.py            # Federated Client
│   │   ├── server.py            # Federated Server
│   │   └── aggregation.py       # 집계 전략 (FedAvg, FedProx, FedAdam)
│   └── utils/
│       ├── __init__.py
│       ├── metrics.py           # 평가 메트릭
│       ├── logger.py            # 로깅 유틸
│       └── config.py            # 설정 관리
├── preprocessed data/           # 전처리된 가구 데이터 (50 CSV files)
├── data/                        # 원본 기상 데이터
├── logs/                        # 학습 로그 (자동 생성)
├── checkpoints/                 # 모델 체크포인트 (자동 생성)
├── experiments/                 # 실험 스크립트
├── tests/                       # 테스트 코드
├── train_federated.py           # 메인 학습 스크립트
├── evaluate.py                  # 평가 스크립트
├── requirements.txt             # Python 의존성
├── setup.py                     # 패키지 설정
└── README.md                    # 본 문서
```

---

## ⚙️ 설정

`config/config.yaml` 파일에서 모든 하이퍼파라미터를 설정할 수 있습니다.

### 주요 설정 항목

#### 데이터 설정

```yaml
data:
  seq_length: 168          # 입력 시퀀스 길이 (7일 * 24시간)
  forecast_horizon: 24     # 예측 기간 (24시간)
  batch_size: 32
  train_ratio: 0.7         # 학습 데이터 비율
  val_ratio: 0.15          # 검증 데이터 비율
  test_ratio: 0.15         # 테스트 데이터 비율
```

#### 모델 설정

```yaml
model:
  name: "LSTM"             # LSTM 또는 BiLSTM
  hidden_size: 64          # LSTM 은닉 유닛 수
  num_layers: 2            # LSTM 레이어 수
  dropout: 0.2             # 드롭아웃 비율
```

#### Federated Learning 설정

```yaml
federated:
  aggregation_strategy: "fedavg"  # fedavg, fedprox, fedadam
  num_rounds: 50                   # 학습 라운드 수
  client_fraction: 1.0             # 라운드당 클라이언트 비율
  local_epochs: 5                  # 로컬 학습 에폭
  random_selection: false          # 랜덤 클라이언트 선택
```

#### 학습 설정

```yaml
training:
  optimizer: "adam"                      # adam, sgd, adamw
  learning_rate: 0.001
  early_stopping_patience: 10            # 조기 종료 patience
```

---

## 📊 평가 지표

시스템은 다음 메트릭을 자동으로 계산합니다:

- **RMSE** (Root Mean Squared Error): 예측 오차의 제곱근
- **MAE** (Mean Absolute Error): 평균 절대 오차
- **MAPE** (Mean Absolute Percentage Error): 평균 절대 백분율 오차
- **R²** (R-squared): 결정 계수
- **SMAPE** (Symmetric MAPE): 대칭 MAPE

### 예시 출력

```
==================================================
Test Set Metrics
==================================================
RMSE      : 0.1234
MAE       : 0.0987
MAPE      : 5.43%
MSE       : 0.0152
R2        : 0.8765
SMAPE     : 5.21%
==================================================
```

---

## 🔬 고급 기능

### 1. 다양한 집계 전략

#### FedAvg (기본)
```python
aggregation_strategy: "fedavg"
```

#### FedProx (Proximal 정규화)
```python
aggregation_strategy: "fedprox"
proximal_mu: 0.01
```

#### FedAdam (적응형 서버 최적화)
```python
aggregation_strategy: "fedadam"
server_lr: 0.01
beta1: 0.9
beta2: 0.999
```

### 2. TensorBoard 통합

```bash
# 학습 중 TensorBoard 실행
tensorboard --logdir logs/
```

### 3. 모델 체크포인트

- `best_model.pt`: 검증 손실이 가장 낮은 모델
- `final_model.pt`: 마지막 라운드의 모델
- `checkpoint_round_N.pt`: N번째 라운드의 체크포인트

---

## 🧪 실험 예시

### 실험 1: 기본 FedAvg

```bash
python train_federated.py \
  --config config/config.yaml \
  --seed 42
```

### 실험 2: FedProx 비교

```yaml
# config/fedprox.yaml
federated:
  aggregation_strategy: "fedprox"
  proximal_mu: 0.01
```

```bash
python train_federated.py --config config/fedprox.yaml
```

### 실험 3: BiLSTM 모델

```yaml
# config/bilstm.yaml
model:
  name: "BiLSTM"
  hidden_size: 128
```

```bash
python train_federated.py --config config/bilstm.yaml
```

---

## 👥 팀원

### NICE Team

- **김민수**: 총괄 및 모델 구상
- **박태섭**: 데이터 전처리 및 모델 구상
- **이해중**: 데이터 전처리 및 모델 구상

---

## 🏆 성과

> **본선진출** ✅

---

## 📚 참고 자료

### Federated Learning

- McMahan et al. (2017) - [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://arxiv.org/abs/1602.05629)
- Li et al. (2020) - [Federated Optimization in Heterogeneous Networks](https://arxiv.org/abs/1812.06127)
- [Google AI Blog - Federated Learning](https://ai.googleblog.com/2017/04/federated-learning-collaborative.html)

### 구현 참고

- [PySyft Tutorial](https://github.com/OpenMined/PySyft/tree/dev)
- [Federated Learning on Raspberry Pis](https://blog.openmined.org/federated-learning-of-a-rnn-on-raspberry-pis/)
- [Raspberry Pi's & Federated Learning](https://mc.ai/raspberry-pis-federated-learning/)

### 시계열 예측

- LSTM Networks for Time Series Forecasting
- Attention Mechanisms in Time Series

---

## 📝 라이선스

이 프로젝트는 교육 및 연구 목적으로 개발되었습니다.

---

## 🤝 기여

프로젝트 개선을 위한 제안이나 버그 리포트는 환영합니다!

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📧 문의

프로젝트에 대한 문의사항이 있으시면 이슈를 생성해주세요.

---

**Built with ❤️ by NICE Team**
