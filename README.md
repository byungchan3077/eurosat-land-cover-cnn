# 위성 이미지 토지피복 분류: EuroSAT × CNN

Sentinel-2 위성 이미지(64×64, 10 m/pixel)를 10개 토지피복 클래스로 분류하는 PyTorch 프로젝트입니다.
단순한 CNN에서 출발해 **한 번에 한 가지만 바꾸는 단계적 실험**으로 각 기법이 성능에 어떤 영향을 주는지 확인했습니다.

- **최종 성능:** 사전학습 ResNet-18 **98.54%** (macro-F1 0.9847), 처음부터 학습한 CNN 최고 **97.48%**
- **실행 환경:** Google Colab (T4 GPU), PyTorch

## 결과

| 단계 | 변경 사항 | Test Acc | Macro-F1 | 변화 |
|---|---|---|---|---|
| S0 | Baseline CNN (3 conv, 증강 없음) | 90.96% | 0.9064 | 기준 |
| S1 | + 데이터 증강 | 94.91% | 0.9479 | **+3.94pp** |
| S2 | + 깊이 (4 stage × 2 conv) | 96.72% | 0.9666 | +1.81pp |
| S3 | + BatchNorm | 97.48% | 0.9741 | +0.76pp |
| S4 | + Dropout | 97.33% | 0.9726 | −0.15pp (노이즈 범위) |
| S5 | 사전학습 ResNet-18 미세조정 | **98.54%** | **0.9847** | +1.20pp |

![validation accuracy](assets/val_accuracy_by_step.png)

## 핵심 발견

- **증강이 가장 큰 개선을 만들었다 (+3.94pp).** Baseline은 val loss가 12에폭부터 다시 올라가는 전형적인 과적합을 보였고(train-val 격차 8.7pp), 증강 후 격차가 1.8pp로 줄었습니다.
- **깊이는 예측한 클래스에서 효과가 났다.** 수용 영역을 약 22px에서 약 76px로 넓히면 길쭉한 구조(고속도로, 강)를 한 번에 볼 수 있을 것이라고 예상했고, 실제로 Highway와 River의 F1 상승폭이 평균의 약 2배였습니다. 두 클래스 간 혼동은 **49 → 23 → 11 → 11 → 11 → 4건**으로, 깊이를 늘린 뒤 이후 단계에서도 유지되어 개선 원인을 깊이로 특정할 수 있었습니다.
- **BatchNorm은 주로 수렴 속도를 높였다.** val 정확도 90% 도달이 9에폭에서 5에폭으로 빨라졌습니다.
- **Dropout은 효과가 없었다.** 이미 과적합이 거의 없는 상태(격차 0.6pp)라 줄일 것이 없었고, 변화량(−0.15pp)은 test 표준오차(약 ±0.2pp) 안에 있습니다.
- **남은 오류는 대부분 농작물과 식생 클래스 사이**에 있습니다(최종 오류 79건 중 최소 42건). RGB만으로는 구분 단서가 부족한 영역이라, 근적외선 밴드 추가가 다음 개선 방향입니다.

| 클래스별 F1 | 혼동 행렬 (Baseline vs Improved) |
|---|---|
| ![per-class F1](assets/per_class_f1.png) | ![confusion matrices](assets/confusion_matrices.png) |

## 실험 설계에서 내린 결정들

- **데이터 분할 7:1:2 (층화):** test는 클래스별 지표를 위해 가장 작은 클래스에서도 400장을 확보하고, val은 체크포인트 선택용으로 전체 정확도만 보면 되므로 작게 잡았습니다.
- **정규화:** ImageNet 값 대신 EuroSAT **train 세트에서만** 계산한 채널별 평균/표준편차를 사용했습니다(데이터 누수 방지). 사전학습 모델(S5)에서만 ImageNet 값을 사용했습니다.
- **증강은 위성 이미지의 성질에 맞춰 선택했습니다.**
  - 사용: 상하·좌우 뒤집기, 90도 회전(위에서 내려다본 사진이라 방향 개념이 없음), 약한 밝기·대비 변화(계절, 태양 고도, 연무)
  - 제외: 확대·자르기(모든 이미지가 10 m/pixel로 고정이라 물체 크기 자체가 클래스 단서), 색조 변화(색이 핵심 단서)
- **클래스 불균형(1.5:1)은 따로 처리하지 않고** 클래스별 recall과 macro-F1로 확인했습니다. 가장 작은 Pasture 클래스도 다른 클래스와 비슷한 recall을 보였습니다.
- **모델 선택은 val 정확도로만** 했고, test는 마지막에 한 번만 사용했습니다.

## 실패 사례

![failure cases](assets/failure_cases.png)

최종 모델이 가장 확신하며 틀린 사례들은 세 종류로 나뉩니다. 여러 토지가 섞인 패치(예: 가장자리에 도로가 살짝 지나가는 밭), 실제로 생김새가 비슷한 경우(직선으로 정비된 수로를 고속도로로 판단), 그리고 연무로 색이 틀어지거나 건조 지역 과수원처럼 일반적이지 않은 이미지입니다.

## 실행 방법

1. `eurosat_land_cover_cnn.ipynb`를 Google Colab에서 엽니다.
2. 런타임 → 런타임 유형 변경 → **T4 GPU**를 선택합니다.
3. 런타임 → 모두 실행. 데이터셋은 자동으로 다운로드되며, 6단계 학습 전체에 T4 기준 약 1시간이 걸립니다.

로컬에서 실행하려면 `pip install -r requirements.txt` 후 Jupyter로 열면 됩니다.
GPU 연산의 비결정성 때문에 재실행 시 수치가 소수점 단위로 조금 다를 수 있습니다.

## 저장소 구조

```
├── eurosat_land_cover_cnn.ipynb   # 전체 코드, 출력, 분석 (실행 결과 포함)
├── assets/                        # README용 그림
├── requirements.txt
└── README.md
```

## 참고

- Helber et al. (2019), *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*, IEEE JSTARS. Contains modified Copernicus Sentinel-2 data.
- Simonyan & Zisserman (2015), *Very Deep Convolutional Networks for Large-Scale Image Recognition* (VGG)
- He et al. (2016), *Deep Residual Learning for Image Recognition* (ResNet)

