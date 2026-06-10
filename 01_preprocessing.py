"""
공공 민원 유형 분류 - 데이터 전처리 및 품질 검증
AI Hub 민원 업무 자동화 언어 데이터(#619) 기반
"""

import json
import os
import re
import random
import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── 경로 설정 ──────────────────────────────────────────────
BASE_PATH = '/content/drive/MyDrive/민원/datasets/(질문만)143.민원 업무 효율, 자동화를 위한 언어 AI 학습데이터/01.데이터/1.Training/원천데이터/TS1'
SAVE_PATH = '/content/drive/MyDrive/민원/datasets/'

# ── 카테고리 → 유형 매핑 ───────────────────────────────────
CATEGORY_MAP = {
    '교통': ['교통', '자동차'],
    '환경': ['환경미화', '상하수도', '위생'],
    '시설': ['안전건설', '건축허가'],
    '기타': ['공통', '경제', '복지', '행정', '세무',
             '농업_축산', '산림', '토지', '정보통신',
             '문화_체육_관광', '보건소'],
}

TARGET_PER_CLASS = 7500

# ── 샘플링 ─────────────────────────────────────────────────
all_data = []

for label, folder_names in CATEGORY_MAP.items():
    pool = []
    for folder in folder_names:
        folder_path = os.path.join(BASE_PATH, folder)
        if not os.path.exists(folder_path):
            continue
        for fname in os.listdir(folder_path):
            if not fname.endswith('.json'):
                continue
            with open(os.path.join(folder_path, fname),
                      'r', encoding='utf-8') as f:
                data = json.load(f)
            pool.extend(data)

    sampled = random.sample(pool, min(TARGET_PER_CLASS, len(pool)))
    for item in sampled:
        all_data.append({
            'id':    item['id'],
            'text':  item['Q_refined'],
            'label': label
        })
    print(f"[{label}] {len(sampled):,}건 샘플링 완료")

df = pd.DataFrame(all_data)

# ── 텍스트 정제 ────────────────────────────────────────────
# 원천 데이터에서 개인정보(주소, 이름 등)는 #@주소#, #@이름# 형식으로
# 이미 마스킹 처리되어 있음. 추가 전처리: 공백 정규화, 특수문자 제거.
def clean_text(text):
    text = str(text)
    text = re.sub(r'\s+', ' ', text)       # 연속 공백 정규화
    text = re.sub(r'[^\w\s\.\,\!\?\(\)\#\@]', '', text)  # 불필요한 특수문자 제거
    return text.strip()

df['text']     = df['text'].apply(clean_text)
df['text_len'] = df['text'].str.len()

# ── 길이 구간 설정 (Quantile 기반) ────────────────────────
q33 = df['text_len'].quantile(0.33)  # 32자
q66 = df['text_len'].quantile(0.66)  # 49자

print(f"Q33: {q33:.0f}자 / Q66: {q66:.0f}자")

def assign_length_bin(length):
    if length <= q33:   return '단문'
    elif length <= q66: return '중문'
    else:               return '장문'

df['length_bin'] = df['text_len'].apply(assign_length_bin)
df['label_id']   = df['label'].map(
    {'교통': 0, '환경': 1, '시설': 2, '기타': 3})

# ── 데이터 품질 검증 ───────────────────────────────────────
# 레이블 분포 확인
print("\n[레이블 분포]")
print(df['label'].value_counts())

# 길이 구간 분포 확인
print("\n[길이 구간 분포]")
print(df['length_bin'].value_counts())

# 무작위 샘플링 기반 5% 수동 검수용 샘플 출력
# 텍스트-레이블 정합성 및 마스킹 처리 상태를 육안으로 확인
INSPECTION_RATIO = 0.05
n_inspect = int(len(df) * INSPECTION_RATIO)
inspect_df = df.sample(n=n_inspect, random_state=SEED)

print(f"\n[수동 검수 샘플: {n_inspect}건 (전체의 {INSPECTION_RATIO*100:.0f}%)]")
for lbl in ['교통', '환경', '시설', '기타']:
    subset = inspect_df[inspect_df['label'] == lbl]
    print(f"\n  ── {lbl} ({len(subset)}건) ──")
    for _, row in subset.head(3).iterrows():
        print(f"  [{row['label']}] {row['text'][:60]}")

# 검수 샘플 저장 (수동 확인용)
inspect_df.to_csv(SAVE_PATH + 'inspection_sample.csv',
                  index=False, encoding='utf-8-sig')
print(f"\n검수 샘플 저장 완료: inspection_sample.csv")

# ── 전체 데이터 저장 ───────────────────────────────────────
df.to_csv(SAVE_PATH + '민원_최종_3만건.csv',
          index=False, encoding='utf-8-sig')
print(f"\n총 {len(df):,}건 저장 완료")