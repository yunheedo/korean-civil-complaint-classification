"""
공공 민원 유형 분류 - 베이스라인 실험
Random Baseline / Majority Baseline / TF-IDF + Logistic Regression
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, accuracy_score,
                             classification_report,
                             confusion_matrix)
import warnings
warnings.filterwarnings('ignore')

SEED      = 42
SAVE_PATH = '/content/drive/MyDrive/민원/datasets/'

train_df = pd.read_csv(SAVE_PATH + 'train.csv')
test_df  = pd.read_csv(SAVE_PATH + 'test.csv')

X_train = train_df['text'].astype(str)
y_train = train_df['label_id']
X_test  = test_df['text'].astype(str)
y_test  = test_df['label_id']

# ── Random Baseline ────────────────────────────────────────
print("【실험 0-1】 Random Baseline (10회 평균)")
random_f1s, random_accs = [], []
for seed in range(10):
    np.random.seed(seed)
    preds = np.random.choice([0, 1, 2, 3], size=len(y_test))
    random_f1s.append(f1_score(y_test, preds, average='macro'))
    random_accs.append(accuracy_score(y_test, preds))
print(f"Macro F1 : {np.mean(random_f1s):.4f} "
      f"± {np.std(random_f1s):.4f}")
print(f"Accuracy : {np.mean(random_accs):.4f} "
      f"± {np.std(random_accs):.4f}")

# ── Majority Baseline ──────────────────────────────────────
print("\n【실험 0-2】 Majority Baseline (항상 교통=0 예측)")
majority_preds = np.zeros(len(y_test), dtype=int)
print(f"Macro F1 : {f1_score(y_test, majority_preds, average='macro'):.4f}")
print(f"Accuracy : {accuracy_score(y_test, majority_preds):.4f}")

# ── TF-IDF + Logistic Regression ──────────────────────────
print("\n【실험 0-3】 TF-IDF + Logistic Regression")

vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    sublinear_tf=True
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)

lr = LogisticRegression(
    C=1.0, max_iter=1000,
    class_weight='balanced', random_state=SEED)
lr.fit(X_train_tfidf, y_train)
lr_preds = lr.predict(X_test_tfidf)

tfidf_macro_f1 = f1_score(y_test, lr_preds, average='macro')
print(f"Macro F1        : {tfidf_macro_f1:.4f}")
print(f"Accuracy        : {accuracy_score(y_test, lr_preds):.4f}")
print(f"Macro Precision : "
      f"{f1_score(y_test, lr_preds, average='macro'):.4f}")
print(f"Macro Recall    : "
      f"{f1_score(y_test, lr_preds, average='macro'):.4f}")
print(f"Weighted F1     : "
      f"{f1_score(y_test, lr_preds, average='weighted'):.4f}")

print("\n[Classification Report]")
print(classification_report(
    y_test, lr_preds,
    target_names=['교통', '환경', '시설', '기타']))

print("[Confusion Matrix]")
print(confusion_matrix(y_test, lr_preds))

# ── 길이별 TF-IDF 성능 ────────────────────────────────────
print("\n【길이별 TF-IDF 성능】")
for bin_name in ['단문', '중문', '장문']:
    mask  = test_df['length_bin'] == bin_name
    f1    = f1_score(y_test[mask], lr_preds[mask], average='macro')
    acc   = accuracy_score(y_test[mask], lr_preds[mask])
    avg_l = test_df.loc[mask, 'text_len'].mean() \
            if 'text_len' in test_df.columns else 0
    print(f"  [{bin_name}] Macro F1={f1:.4f}  "
          f"Acc={acc:.4f}  n={mask.sum()}")

print(f"\n✅ TF-IDF Macro F1: {tfidf_macro_f1:.4f} "
      f"(Relative Gain 기준점)")

# 예측 결과 저장
test_df = test_df.copy()
test_df['tfidf_pred'] = lr_preds
test_df.to_csv(SAVE_PATH + 'experiment/predictions/tfidf.csv',
               index=False, encoding='utf-8-sig')