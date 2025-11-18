# 빠른 시작 가이드

이 가이드는 Federated Learning 시스템을 빠르게 실행하는 방법을 안내합니다.

## 1. 환경 설정 (5분)

```bash
# 1. 저장소 클론 (이미 클론된 경우 건너뛰기)
cd Federated-Learning

# 2. 의존성 설치
pip install -r requirements.txt
```

## 2. 데이터 확인 (1분)

```bash
# 전처리된 데이터가 있는지 확인
ls "preprocessed data"/*.csv | wc -l
```

50개 정도의 CSV 파일이 있어야 합니다.

## 3. 학습 시작 (10-30분)

### 옵션 A: 빠른 테스트 (소규모)

테스트를 위해 적은 라운드로 빠르게 실행:

```bash
# config/config.yaml에서 num_rounds를 5로 변경
python train_federated.py
```

### 옵션 B: 전체 학습

기본 설정으로 전체 학습:

```bash
python train_federated.py
```

학습 중 다음과 같은 출력을 볼 수 있습니다:

```
============================================================
Round 1/50
============================================================
Selected 50 clients out of 50
Training - Average Loss: 0.3456
Validation Metrics:
  Loss: 0.2987
  RMSE: 0.1543
  MAE: 0.1234
  MAPE: 8.76%
Saved best model (loss: 0.2987)
```

## 4. 모델 평가 (1분)

```bash
# 최고 성능 모델 평가
python evaluate.py --model checkpoints/best_model.pt

# 가구별 성능도 확인
python evaluate.py --model checkpoints/best_model.pt --per-household
```

## 5. 결과 확인

학습이 완료되면 다음 파일들이 생성됩니다:

- `checkpoints/best_model.pt` - 최고 성능 모델
- `checkpoints/final_model.pt` - 최종 모델
- `logs/*.log` - 학습 로그

## 설정 커스터마이징

### CPU만 사용하기

```bash
python train_federated.py --device cpu
```

### 학습 라운드 줄이기

`config/config.yaml` 수정:

```yaml
federated:
  num_rounds: 10  # 기본값 50에서 10으로 변경
```

### 다른 집계 전략 시도

`config/config.yaml` 수정:

```yaml
federated:
  aggregation_strategy: "fedprox"  # fedavg, fedprox, fedadam
  proximal_mu: 0.01  # FedProx 사용 시
```

## 문제 해결

### CUDA 오류

```bash
python train_federated.py --device cpu
```

### 메모리 부족

`config/config.yaml`에서 배치 크기 줄이기:

```yaml
data:
  batch_size: 16  # 기본값 32에서 16으로
```

### 데이터 파일 없음

데이터 디렉토리 확인:

```bash
ls "preprocessed data/"
```

파일이 없다면 원본 데이터를 전처리해야 합니다.

## 다음 단계

- `README_NEW.md`에서 전체 문서 확인
- `config/config.yaml`에서 모든 설정 옵션 탐색
- 다양한 모델과 하이퍼파라미터 실험

## 도움이 필요하신가요?

- 전체 문서: `README_NEW.md`
- 설정 파일: `config/config.yaml`
- 코드 예시: `src/` 디렉토리

---

Happy Federated Learning! 🚀
