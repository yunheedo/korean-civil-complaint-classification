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