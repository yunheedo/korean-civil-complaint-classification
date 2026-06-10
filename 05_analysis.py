"""
공공 민원 유형 분류 - 조건별 성능 분석
유형별 / 길이별 / 오분류 패턴 (심층 분석 포함) / McNemar 검정
논문 기준: 3.6절 통계 검증, 4.2절 오분류 분석, 4.3절 길이별 분석
"""

import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from statsmodels.stats.contingency_tables import mcnemar

SAVE_PATH = '/content/drive/MyDrive/민원/datasets/'
test_df   = pd.read_csv(SAVE_PATH + 'test.csv')
PRED_DIR  = SAVE_PATH + 'experiment/predictions/'
MODELS    = ['kobert', 'koelectra', 'kcbert']
label_map = {0: '교통', 1: '환경', 2: '시설', 3: '기타'}

# ── 예측 파일 로드 ─────────────────────────────────────────
# ※ 실험 당시 kcbert 예측 파일은 krbert.csv로 저장됨
#   논문 본문에서는 KcBERT로 통일하여 표기
preds = {}
file_map = {
    'kobert':    'kobert.csv',
    'koelectra': 'koelectra.csv',
    'kcbert':    'krbert.csv',   # 저장 파일명 주의
}
for model in MODELS:
    df = pd.read_csv(PRED_DIR + file_map[model])
    df['length_bin'] = test_df['length_bin'].values
    df['label']      = df['label_id'].map(label_map)
    df['pred_label'] = df['pred'].map(label_map)
    preds[model]     = df

# ══════════════════════════════════════════════════════════
# 1. 유형별 성능 (논문 표 3)
# ══════════════════════════════════════════════════════════
print("=" * 60)
print("【유형별 F1】 (논문 표 3)")
print("=" * 60)
for model in MODELS:
    print(f"\n[{model}]")
    for lbl in ['교통', '환경', '시설', '기타']:
        mask    = preds[model]['label'] == lbl
        f1      = f1_score(
            preds[model].loc[mask, 'label_id'],
            preds[model].loc[mask, 'pred'],
            average='macro')
        n       = mask.sum()
        correct = (preds[model].loc[mask, 'label_id'] ==
                   preds[model].loc[mask, 'pred']).sum()
        print(f"  {lbl}: F1={f1:.4f}  "
              f"정분류율={correct}/{n} ({correct/n*100:.1f}%)")

# ══════════════════════════════════════════════════════════
# 2. 길이별 성능 (논문 표 5, 표 6)
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("【길이별 Macro F1 및 오분류율】 (논문 표 5, 표 6)")
print("=" * 60)
for model in MODELS:
    print(f"\n[{model}]")
    for bin_name in ['단문', '중문', '장문']:
        mask  = preds[model]['length_bin'] == bin_name
        f1    = f1_score(
            preds[model].loc[mask, 'label_id'],
            preds[model].loc[mask, 'pred'],
            average='macro')
        acc   = accuracy_score(
            preds[model].loc[mask, 'label_id'],
            preds[model].loc[mask, 'pred'])
        total = mask.sum()
        wrong = (preds[model].loc[mask, 'label_id'] !=
                 preds[model].loc[mask, 'pred']).sum()
        print(f"  {bin_name}: Macro F1={f1:.4f}  "
              f"Acc={acc:.4f}  n={total}  "
              f"오분류={wrong}건 ({wrong/total*100:.1f}%)")

# ══════════════════════════════════════════════════════════
# 3. 오분류 패턴 분석 (논문 표 4, 4.2절)
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("【모델별 오분류 패턴】 (논문 표 4)")
print("=" * 60)

N_SAMPLES = 3  # 패턴별 출력 샘플 수

for model in MODELS:
    df    = preds[model]
    wrong = df[df['label_id'] != df['pred']].copy()
    wrong['pattern'] = wrong['label'] + ' → ' + wrong['pred_label']

    print(f"\n{'='*60}")
    print(f"  [{model}] 전체 오분류: {len(wrong)}건 "
          f"({len(wrong)/len(df)*100:.1f}%)")
    print(f"{'='*60}")

    for pattern, cnt in wrong['pattern'].value_counts().items():
        sub = wrong[wrong['pattern'] == pattern]

        # 길이 분포
        bin_dist = sub['length_bin'].value_counts().to_dict()
        dist_str = ", ".join(
            f"{b}:{bin_dist.get(b,0)}"
            for b in ['단문', '중문', '장문'])

        print(f"\n▶ {pattern}: {cnt}건  [{dist_str}]")
        for i, (_, row) in enumerate(
                sub.head(N_SAMPLES).iterrows(), 1):
            display = (row['text'] if len(row['text']) <= 80
                       else row['text'][:80] + '...')
            print(f"  [{i}] ({row['length_bin']}) {display}")

# ── 세 모델 공통 오분류 ────────────────────────────────────
print("\n" + "=" * 60)
print("【세 모델 공통 오분류】 (논문 4.2절)")
print("=" * 60)

common_mask = (
    (preds['kobert']['label_id']    != preds['kobert']['pred']) &
    (preds['koelectra']['label_id'] != preds['koelectra']['pred']) &
    (preds['kcbert']['label_id']    != preds['kcbert']['pred'])
)
common_df = preds['kobert'][common_mask].copy()
common_df['pattern'] = (
    common_df['label'] + ' → ' + common_df['pred_label'])

print(f"세 모델 공통 오분류: {common_mask.sum()}건 "
      f"(테스트셋 대비 {common_mask.sum()/len(preds['kobert'])*100:.1f}%)")

for pattern, cnt in common_df['pattern'].value_counts().items():
    sub = common_df[common_df['pattern'] == pattern]
    print(f"\n▶ {pattern}: {cnt}건")
    for i, (_, row) in enumerate(sub.head(2).iterrows(), 1):
        display = (row['text'] if len(row['text']) <= 80
                   else row['text'][:80] + '...')
        print(f"  [{i}] {display}")

# ══════════════════════════════════════════════════════════
# 4. 유형 × 길이 교차 분석 (논문 표 7~10, 4.4절)
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("【유형 × 길이 교차 정분류율】 (논문 표 8~10)")
print("=" * 60)

label_order = ['교통', '환경', '시설', '기타']
bin_order   = ['단문', '중문', '장문']

# 셀별 샘플 수 (표 7)
print("\n[셀별 샘플 수 — 논문 표 7]")
ref = preds['kobert']
cross_n = pd.crosstab(ref['label'], ref['length_bin'])[bin_order]
cross_n = cross_n.loc[label_order]
print(cross_n.to_string())

# 모델별 교차 정분류율
for model in MODELS:
    df = preds[model]
    print(f"\n[{model} 교차 정분류율]")
    header = f"{'':6s}" + "".join(f"{b:>8s}" for b in bin_order)
    print(header)
    for lbl in label_order:
        row_str = f"{lbl:6s}"
        for bin_name in bin_order:
            mask = (df['label'] == lbl) & (df['length_bin'] == bin_name)
            sub  = df[mask]
            if len(sub) == 0:
                row_str += f"{'N/A':>8s}"
                continue
            acc = (sub['label_id'] == sub['pred']).mean()
            row_str += f"{acc:>8.4f}"
        print(row_str)

# ══════════════════════════════════════════════════════════
# 5. McNemar 검정 (논문 표 2, 3.6절)
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("【McNemar 검정】 유의수준 α=0.05 (논문 표 2)")
print("=" * 60)

def mcnemar_test(model_a, model_b):
    a_correct = (preds[model_a]['label_id'] ==
                 preds[model_a]['pred']).astype(int)
    b_correct = (preds[model_b]['label_id'] ==
                 preds[model_b]['pred']).astype(int)
    agree    = ((a_correct == 1) & (b_correct == 1)).sum()
    a_only   = ((a_correct == 1) & (b_correct == 0)).sum()
    b_only   = ((a_correct == 0) & (b_correct == 1)).sum()
    disagree = ((a_correct == 0) & (b_correct == 0)).sum()
    table    = [[agree, a_only], [b_only, disagree]]
    result   = mcnemar(table, exact=False, correction=True)
    match_rate = (a_correct == b_correct).mean() * 100
    return result.pvalue, match_rate

pairs = [
    ('kobert',    'koelectra'),
    ('kobert',    'kcbert'),
    ('koelectra', 'kcbert'),
]
for a, b in pairs:
    p, match = mcnemar_test(a, b)
    sig = "유의함" if p < 0.05 else "유의하지 않음"
    print(f"  {a} vs {b}: "
          f"일치율={match:.2f}%  p={p:.4f}  → {sig}")