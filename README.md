# 한국어 공공 민원 유형 분류 — BERT 계열 모델 조건별 성능 분석

## 개요

AI Hub 공공 민원 데이터(민원 업무 자동화 언어 데이터 #619) 30,000건을 활용하여
KoBERT, KoELECTRA-v3, KcBERT 세 모델의 민원 유형 분류 성능을 비교하고,
문장 길이 조건(단문/중문/장문)에 따른 성능 변화를 분석한 학부 졸업논문의 실험 코드입니다.

## 실험 환경

- Python 3.10
- PyTorch 2.x
- transformers 4.40.0
- scikit-learn 1.x
- statsmodels 0.14.x
- Google Colab Pro+ (A100 GPU)

## 레포지토리 구조
.
├── README.md
├── 01_preprocessing.py
├── 02_train_test_split.py
├── 03_baseline.py
├── 04_bert_finetuning.py
├── 05_analysis.py
└── results/
└── metrics/

## 실행 순서

```bash
# 1. 데이터 전처리 및 품질 검증 (샘플링, 정제, 길이 구간 설정)
python 01_preprocessing.py

# 2. Train / Validation / Test 분할
python 02_train_test_split.py

# 3. 베이스라인 실험
python 03_baseline.py

# 4. BERT 계열 모델 파인튜닝 (순차 실행, 모델당 약 20~40분 소요)
python 04_bert_finetuning.py

# 5. 조건별 성능 분석
python 05_analysis.py
```

## 데이터

본 실험에 사용한 데이터는 AI Hub에서 제공하는 공공 데이터로,
저작권 및 이용 약관에 따라 레포지토리에 포함하지 않습니다.
아래 링크에서 직접 신청하여 다운로드할 수 있습니다.

- [민원 업무 자동화 언어 데이터 (#619)](https://www.aihub.or.kr)

데이터 다운로드 후 `BASE_PATH` 변수를 실제 경로로 수정하여 사용하세요.

## 주요 실험 결과

| 모델 | Macro F1 | Relative Gain |
|---|---|---|
| TF-IDF + LR (베이스라인) | 0.7943 | 기준 |
| KoBERT | 0.8698 | +9.5% |
| KoELECTRA-v3 | 0.8666 | +9.1% |
| KcBERT | 0.8565 | +7.8% |

문장 길이별 성능 하락폭 (단문→장문):
TF-IDF 0.1237 / KoBERT 0.0864 / KoELECTRA 0.0902 / KcBERT 0.1069

## 참고 사항

- 모든 실험은 Random Seed=42로 고정하여 재현성을 확보하였습니다.
- Max Sequence Length=128로 고정하였으며, 장문 민원 일부에서 후반부 절삭이 발생할 수 있습니다.