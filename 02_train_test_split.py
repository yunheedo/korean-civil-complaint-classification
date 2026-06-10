"""
공공 민원 유형 분류 - Train/Test 분할
Train 21,600건 / Val 2,700건 / Test 2,700건
"""

import pandas as pd
from sklearn.model_selection import train_test_split

SEED      = 42
SAVE_PATH = '/content/drive/MyDrive/민원/datasets/'

df = pd.read_csv(SAVE_PATH + '민원_최종_3만건.csv')
df['label_id'] = df['label'].map(
    {'교통': 0, '환경': 1, '시설': 2, '기타': 3})

# Train(80%) / Temp(20%) 분할
X = df['text'].values
y = df['label_id'].values

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)

# Val(10%) / Test(10%) 분할
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5, random_state=SEED, stratify=y_temp)

print(f"Train: {len(X_train):,}건")
print(f"Val:   {len(X_val):,}건")
print(f"Test:  {len(X_test):,}건")

# DataFrame으로 저장
train_df = pd.DataFrame({'text': X_train, 'label_id': y_train})
val_df   = pd.DataFrame({'text': X_val,   'label_id': y_val})
test_df  = pd.DataFrame({'text': X_test,  'label_id': y_test})

# label 컬럼 복원
id_to_label = {0: '교통', 1: '환경', 2: '시설', 3: '기타'}
for d in [train_df, val_df, test_df]:
    d['label'] = d['label_id'].map(id_to_label)

# length_bin 복원
full_df = pd.read_csv(SAVE_PATH + '민원_최종_3만건.csv')
text_to_bin = dict(zip(full_df['text'], full_df['length_bin']))
for d in [train_df, val_df, test_df]:
    d['length_bin'] = d['text'].map(text_to_bin)

train_df.to_csv(SAVE_PATH + 'train.csv', index=False, encoding='utf-8-sig')
val_df.to_csv(SAVE_PATH   + 'val.csv',   index=False, encoding='utf-8-sig')
test_df.to_csv(SAVE_PATH  + 'test.csv',  index=False, encoding='utf-8-sig')

print("\nTest 유형 분포:")
print(test_df['label'].value_counts())
print("\nTest 길이 구간 분포:")
print(test_df['length_bin'].value_counts())