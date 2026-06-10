"""
공공 민원 유형 분류 - BERT 계열 모델 파인튜닝
KoBERT / KoELECTRA-v3 / KcBERT 통일 구조
"""

import os
import json
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer,
                          AutoModelForSequenceClassification)
from sklearn.metrics import (f1_score, accuracy_score,
                             classification_report,
                             confusion_matrix)
import warnings
warnings.filterwarnings('ignore')

# ── 환경 설정 ──────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ── 하이퍼파라미터 ─────────────────────────────────────────
MAX_LEN    = 128
BATCH_SIZE = 16
LR         = 2e-5
EPOCHS     = 10
PATIENCE   = 2
NUM_LABELS = 4

SAVE_PATH = '/content/drive/MyDrive/민원/datasets/'
os.makedirs(SAVE_PATH + 'experiment/models',       exist_ok=True)
os.makedirs(SAVE_PATH + 'experiment/metrics',      exist_ok=True)
os.makedirs(SAVE_PATH + 'experiment/predictions',  exist_ok=True)

# ── 데이터 로드 ────────────────────────────────────────────
train_df = pd.read_csv(SAVE_PATH + 'train.csv')
val_df   = pd.read_csv(SAVE_PATH + 'val.csv')
test_df  = pd.read_csv(SAVE_PATH + 'test.csv')

X_train, y_train = train_df['text'].values, train_df['label_id'].values
X_val,   y_val   = val_df['text'].values,   val_df['label_id'].values
X_test,  y_test  = test_df['text'].values,  test_df['label_id'].values

print(f"Train: {len(X_train):,} / Val: {len(X_val):,} "
      f"/ Test: {len(X_test):,}")

# ── Dataset ────────────────────────────────────────────────
class ComplaintDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts     = list(texts)
        self.labels    = list(labels)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=MAX_LEN,
            padding='max_length',
            return_attention_mask=True
        )
        return {
            'input_ids':      torch.tensor(
                enc['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(
                enc['attention_mask'], dtype=torch.long),
            'labels':         torch.tensor(
                self.labels[idx], dtype=torch.long)
        }

# ── Train / Eval 함수 ──────────────────────────────────────
def train_epoch(model, loader, optimizer):
    model.train()
    preds, labels = [], []
    for batch in loader:
        ids  = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        y    = batch['labels'].to(device)
        optimizer.zero_grad()
        out  = model(input_ids=ids, attention_mask=mask, labels=y)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        preds.extend(out.logits.argmax(1).cpu().numpy())
        labels.extend(y.cpu().numpy())
    return f1_score(labels, preds, average='macro')

def eval_epoch(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids  = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            y    = batch['labels'].to(device)
            out  = model(input_ids=ids, attention_mask=mask)
            preds.extend(out.logits.argmax(1).cpu().numpy())
            labels.extend(y.cpu().numpy())
    return f1_score(labels, preds, average='macro'), preds, labels

# ── 실험 함수 ──────────────────────────────────────────────
def run_experiment(model_name, label):
    print(f"\n{'='*50}")
    print(f"🔥 RUN: {label}  ({model_name})")
    print(f"{'='*50}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, use_fast=False)

    train_loader = DataLoader(
        ComplaintDataset(X_train, y_train, tokenizer),
        batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(
        ComplaintDataset(X_val, y_val, tokenizer),
        batch_size=BATCH_SIZE)
    test_loader = DataLoader(
        ComplaintDataset(X_test, y_test, tokenizer),
        batch_size=BATCH_SIZE)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=NUM_LABELS).to(device)
    optimizer    = torch.optim.AdamW(model.parameters(), lr=LR)

    best_val_f1  = -1
    patience_cnt = 0

    for epoch in range(1, EPOCHS + 1):
        train_f1          = train_epoch(model, train_loader, optimizer)
        val_f1, _, _      = eval_epoch(model, val_loader)
        print(f"Epoch {epoch:2d} | "
              f"train={train_f1:.4f}  val={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1  = val_f1
            patience_cnt = 0
            torch.save(model.state_dict(),
                       SAVE_PATH + f'experiment/models/{label}_best.pt')
            print(f"  ⭐ Best 갱신: {best_val_f1:.4f}")
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"  ⏹ Early stopping")
                break

    # ── Test 평가 ──────────────────────────────────────────
    model.load_state_dict(torch.load(
        SAVE_PATH + f'experiment/models/{label}_best.pt',
        map_location=device))

    test_f1, preds, labels_list = eval_epoch(model, test_loader)
    test_acc = accuracy_score(labels_list, preds)

    print(f"\n{'='*30}")
    print(f"TEST RESULT — {label}")
    print(f"{'='*30}")
    print(f"Macro F1 : {test_f1:.4f}")
    print(f"Accuracy : {test_acc:.4f}")
    print(classification_report(
        labels_list, preds,
        target_names=['교통', '환경', '시설', '기타']))
    print("Confusion Matrix:")
    print(confusion_matrix(labels_list, preds))

    # Relative Gain
    tfidf_f1 = 0.7943
    print(f"Relative Gain vs TF-IDF: "
          f"{(test_f1 - tfidf_f1) / tfidf_f1 * 100:+.2f}%")

    # ── 결과 저장 ──────────────────────────────────────────
    report = classification_report(
        labels_list, preds, output_dict=True)
    with open(SAVE_PATH + f'experiment/metrics/{label}.json',
              'w', encoding='utf-8') as f:
        json.dump({
            'model':     model_name,
            'macro_f1':  test_f1,
            'accuracy':  test_acc,
            'macro_precision': report['macro avg']['precision'],
            'macro_recall':    report['macro avg']['recall'],
            'report':    report
        }, f, ensure_ascii=False, indent=2)

    pd.DataFrame({
        'text':     X_test,
        'label_id': labels_list,
        'pred':     preds
    }).to_csv(SAVE_PATH + f'experiment/predictions/{label}.csv',
              index=False, encoding='utf-8-sig')

    return test_f1

# ── 세 모델 순차 실행 ──────────────────────────────────────
MODELS = {
    'kobert':    'skt/kobert-base-v1',
    'koelectra': 'monologg/koelectra-base-v3-discriminator',
    'kcbert':    'beomi/kcbert-base',
}

results = {}
for label, model_name in MODELS.items():
    results[label] = run_experiment(model_name, label)

print("\n" + "="*50)
print("📊 전체 결과 요약")
print("="*50)
tfidf_f1 = 0.7943
for label, f1 in results.items():
    gain = (f1 - tfidf_f1) / tfidf_f1 * 100
    print(f"  {label:12s}: Macro F1={f1:.4f}  "
          f"Relative Gain={gain:+.2f}%")