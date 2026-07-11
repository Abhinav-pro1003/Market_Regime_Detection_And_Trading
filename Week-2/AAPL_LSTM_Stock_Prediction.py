#!/usr/bin/env python
# coding: utf-8

# 
# # AAPL Stock Price & Direction Prediction with LSTM
# 
# This notebook builds two LSTM (Recurrent Neural Network) models on top of the
# pre-computed `AAPL_features.csv` dataset, which already contains OHLCV data
# and a full set of technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands,
# Stochastic Oscillator, ATR, OBV, VWAP, Z-score, etc.).
# 
# **No feature engineering / data loading is performed here** — we start directly
# from the provided feature dataset, as requested.
# 
# We build two complementary models:
# 
# 1. **Regression model** — predicts the **next-day return** (and from it,
#    the next-day **closing price**).
# 2. **Classification model** — predicts the **direction** of the next-day move
#    (Up = 1 / Down = 0), using `target_direction` as the label.
# 
# Both models use the same 60-day lookback window of technical indicators as
# input. We evaluate with proper train / validation / test splits (chronological,
# no shuffling, no look-ahead leakage), and visualize loss curves, prediction
# errors, and price/direction predictions vs. ground truth.
# 

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import Huber
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                              confusion_matrix, classification_report,
                              roc_curve, auc, accuracy_score)

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 5)

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

tf.keras.utils.set_random_seed(42)
tf.config.experimental.enable_op_determinism()
print("TensorFlow version:", tf.__version__)


# 
# ## 1. Load the Pre-Computed Feature Dataset
# 
# The CSV already contains the closing price plus all technical indicators
# needed (`sma_*`, `ema_*`, `rsi_14`, `macd*`, `bb_*`, `stoch_*`, `atr_*`, `obv*`,
# `vwap*`, `z_score_20`, `roc_*`, `return_*`), along with two pre-computed
# target columns:
# 
# - `future_return` — the next day's percentage return (regression target)
# - `target_direction` — 1 if `future_return > 0`, else 0 (classification target)
# 

# In[2]:


DATA_PATH = "./data/processed/AAPL_features.csv"   # update this path if needed

df = pd.read_csv(DATA_PATH)
df['date'] = pd.to_datetime(df['date'])

print(f"Dataset shape : {df.shape}")
print(f"Date range    : {df['date'].min().date()}  ->  {df['date'].max().date()}")
df.head()


# 
# ## 2. Handle Missing Values
# 
# The 200-day SMA needs 200 prior rows to be defined, so the first ~150 rows
# of the dataset contain NaNs for `sma_200`. We simply drop these warm-up rows
# (no other missing values exist).
# 

# In[3]:


na_counts = df.isna().sum()
print("Columns with missing values:")
print(na_counts[na_counts > 0])

df = df.dropna().reset_index(drop=True)
print(f"\nShape after dropping warm-up rows: {df.shape}")


# 
# ## 3. Exploratory Visualization
# 
# A quick look at the closing price history and the balance of the
# direction-prediction target / next-day return distribution.
# 

# In[4]:


fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(df['date'], df['close'], color='steelblue', linewidth=1.2)
ax.set_title('AAPL Closing Price History', fontsize=14, fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Close Price (USD)')
plt.tight_layout()
plt.show()


# In[5]:


fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

df['target_direction'].value_counts().sort_index().plot(
    kind='bar', ax=axes[0], color=['#e74c3c', '#2ecc71'])
axes[0].set_xticklabels(['Down (0)', 'Up (1)'], rotation=0)
axes[0].set_title('Direction Class Balance')
axes[0].set_ylabel('Number of Days')
for i, v in enumerate(df['target_direction'].value_counts().sort_index()):
    axes[0].text(i, v + 5, str(v), ha='center', fontweight='bold')

axes[1].hist(df['future_return'] * 100, bins=60, color='steelblue', edgecolor='white')
axes[1].axvline(0, color='red', linestyle='--')
axes[1].set_title('Distribution of Next-Day Returns (%)')
axes[1].set_xlabel('Return (%)')
axes[1].set_ylabel('Count')

plt.tight_layout()
plt.show()

print(df['target_direction'].value_counts(normalize=True).rename('proportion'))


# 
# ## 4. Chronological Train / Validation / Test Split + Scaling
# 
# Stock data is time-ordered, so we split **chronologically** (70% train /
# 15% validation / 15% test) — never shuffled, and never using future
# information.
# 
# All scalers (`StandardScaler`) are **fit only on the training set** and then
# applied to validation/test, to avoid look-ahead bias.
# 
# * **Input features (X)**: every indicator column *except* `date`,
#   `future_return`, and `target_direction` (those two would leak the label).
# * **Regression target (y_reg)**: `future_return`, standardized.
# * **Classification target (y_clf)**: `target_direction` (already binary).
# 

# In[6]:


feature_cols = [c for c in df.columns if c not in ['date', 'future_return', 'target_direction']]
print(f"Number of input features: {len(feature_cols)}")
print(feature_cols)

n = len(df)
train_end = int(n * 0.70)
val_end   = int(n * 0.85)

train_df = df.iloc[:train_end].reset_index(drop=True)
val_df   = df.iloc[train_end:val_end].reset_index(drop=True)
test_df  = df.iloc[val_end:].reset_index(drop=True)

print(f"\nTrain: {len(train_df):4d} days  ({train_df['date'].min().date()} -> {train_df['date'].max().date()})")
print(f"Val  : {len(val_df):4d} days  ({val_df['date'].min().date()} -> {val_df['date'].max().date()})")
print(f"Test : {len(test_df):4d} days  ({test_df['date'].min().date()} -> {test_df['date'].max().date()})")


# In[7]:


# Scale input features (fit ONLY on training data)
feature_scaler = StandardScaler()
train_feat = feature_scaler.fit_transform(train_df[feature_cols])
val_feat   = feature_scaler.transform(val_df[feature_cols])
test_feat  = feature_scaler.transform(test_df[feature_cols])

# Scale the regression target (next-day return)
return_scaler = StandardScaler()
train_ret = return_scaler.fit_transform(train_df[['future_return']])
val_ret   = return_scaler.transform(val_df[['future_return']])
test_ret  = return_scaler.transform(test_df[['future_return']])

# Classification target (already 0/1)
train_dir = train_df['target_direction'].values
val_dir   = val_df['target_direction'].values
test_dir  = test_df['target_direction'].values


# 
# ## 5. Build LSTM Input Sequences (Sliding Window)
# 
# For every day `i`, the model sees the **previous 60 trading days** (~3
# months) of indicator values, `features[i-60 : i]`, and must predict the
# outcome of the move from day `i-1` to day `i`:
# 
# - `y_reg` = next-day return realized between day `i-1` and `i`
# - `y_clf` = `target_direction` for that same move (1 = Up, 0 = Down)
# 
# To avoid losing data at the validation/test boundaries, we prepend the final
# 60 rows of the previous split so the first window of each split still has a
# full 60-day history (the scaler parameters themselves are *never* refit on
# val/test data — only the raw window contents are reused for continuity).
# 

# In[8]:


LOOKBACK = 60          # ~3 trading months of history per sample
N_FEATURES = len(feature_cols)

def create_sequences(features, returns, directions, lookback):
    X, y_reg, y_clf = [], [], []
    for i in range(lookback, len(features)):
        X.append(features[i-lookback:i])      # window: days [i-lookback, ..., i-1]
        y_reg.append(returns[i-1, 0])         # return realized from day i-1 -> i
        y_clf.append(directions[i-1])         # 1 if that move was Up, else 0
    return np.array(X), np.array(y_reg), np.array(y_clf)

# --- Training sequences ---
X_train, y_train_reg, y_train_clf = create_sequences(train_feat, train_ret, train_dir, LOOKBACK)

# --- Validation sequences (prepend last LOOKBACK rows of train) ---
val_feat_ext = np.vstack([train_feat[-LOOKBACK:], val_feat])
val_ret_ext  = np.vstack([train_ret[-LOOKBACK:], val_ret])
val_dir_ext  = np.concatenate([train_dir[-LOOKBACK:], val_dir])
X_val, y_val_reg, y_val_clf = create_sequences(val_feat_ext, val_ret_ext, val_dir_ext, LOOKBACK)

# --- Test sequences (prepend last LOOKBACK rows of val) ---
test_feat_ext = np.vstack([val_feat[-LOOKBACK:], test_feat])
test_ret_ext  = np.vstack([val_ret[-LOOKBACK:], test_ret])
test_dir_ext  = np.concatenate([val_dir[-LOOKBACK:], test_dir])
X_test, y_test_reg, y_test_clf = create_sequences(test_feat_ext, test_ret_ext, test_dir_ext, LOOKBACK)

print(f"X_train: {X_train.shape}")
print(f"X_val  : {X_val.shape}")
print(f"X_test : {X_test.shape}")
print(f"\nEach sample = {LOOKBACK} days x {N_FEATURES} indicators")


# 
# ## 6. Model 1 — LSTM Regression (Next-Day Return / Price)
# 
# **Architecture**: stacked LSTM (64 -> 32 units) with dropout for
# regularization, followed by a small dense head.
# 
# **Loss**: `Huber` loss — behaves like MSE for small errors but like MAE for
# large errors, which makes it much more robust to the occasional large outlier
# return (earnings days, market shocks) that would otherwise dominate an MSE
# loss and destabilize training.
# 

# In[9]:


reg_model = Sequential([
    Input(shape=(LOOKBACK, N_FEATURES)),
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1)   # predicted (standardized) next-day return
])

reg_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss=Huber(),
    metrics=['mae']
)

reg_model.summary()


# 
# ### Train the Regression Model
# 
# We use `EarlyStopping` (restores the best validation-loss weights) and
# `ReduceLROnPlateau` to automatically shrink the learning rate if validation
# loss stalls.
# 

# In[10]:


early_stop_reg = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr_reg  = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)

history_reg = reg_model.fit(
    X_train, y_train_reg,
    validation_data=(X_val, y_val_reg),
    epochs=60,
    batch_size=32,
    callbacks=[early_stop_reg, reduce_lr_reg],
    verbose=1
)


# ### Loss Curves — Regression Model

# In[11]:


fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].plot(history_reg.history['loss'], label='Train Loss (Huber)')
axes[0].plot(history_reg.history['val_loss'], label='Val Loss (Huber)')
axes[0].set_title('Regression Model — Loss Curve')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
axes[0].legend()

axes[1].plot(history_reg.history['mae'], label='Train MAE')
axes[1].plot(history_reg.history['val_mae'], label='Val MAE')
axes[1].set_title('Regression Model — MAE Curve')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('MAE (standardized returns)')
axes[1].legend()

plt.tight_layout()
plt.show()


# 
# ### Predicted vs Actual Closing Price (Test Set)
# 
# The model predicts the *standardized next-day return*. We invert the scaling
# and reconstruct the predicted price as:
# 
# ```
# predicted_close[i] = actual_close[i-1] * (1 + predicted_return[i])
# ```
# 

# In[12]:


# Predict standardized next-day returns on the test set, then invert scaling
pred_ret_scaled = reg_model.predict(X_test, verbose=0)
pred_ret = return_scaler.inverse_transform(pred_ret_scaled).ravel()
true_ret = return_scaler.inverse_transform(y_test_reg.reshape(-1, 1)).ravel()

# Reconstruct price level: close[i] = close[i-1] * (1 + return)
prev_close = np.concatenate([[val_df['close'].iloc[-1]], test_df['close'].values[:-1]])
pred_close = prev_close * (1 + pred_ret)
true_close = test_df['close'].values

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_df['date'], true_close, label='Actual Close Price', color='black', linewidth=1.5)
ax.plot(test_df['date'], pred_close, label='Predicted Close Price', color='tomato', linewidth=1.5, alpha=0.85)
ax.set_title('LSTM Regression — Predicted vs Actual Closing Price (Test Set)', fontsize=13, fontweight='bold')
ax.set_xlabel('Date'); ax.set_ylabel('Price (USD)')
ax.legend()
plt.tight_layout()
plt.show()

rmse = np.sqrt(mean_squared_error(true_close, pred_close))
mae  = mean_absolute_error(true_close, pred_close)
mape = np.mean(np.abs((true_close - pred_close) / true_close)) * 100
r2   = r2_score(true_close, pred_close)

print("Price-level metrics on test set:")
print(f"  RMSE : ${rmse:.2f}")
print(f"  MAE  : ${mae:.2f}")
print(f"  MAPE : {mape:.2f}%")
print(f"  R^2  : {r2:.4f}")


# 
# ### Error / Residual Analysis
# 
# A price-level R² close to 1 mostly reflects that `close[i-1]` is already a
# very strong anchor for `close[i]` (prices rarely jump). The **return-level**
# metrics below are the fairer test of whether the model actually learned
# anything about *tomorrow's move*.
# 

# In[13]:


residuals = true_close - pred_close

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

axes[0].plot(test_df['date'], residuals, color='purple', linewidth=1)
axes[0].axhline(0, color='black', linestyle='--')
axes[0].set_title('Prediction Error Over Time')
axes[0].set_xlabel('Date'); axes[0].set_ylabel('Residual (USD)')
axes[0].tick_params(axis='x', rotation=30)

axes[1].hist(residuals, bins=40, color='mediumpurple', edgecolor='white')
axes[1].axvline(0, color='black', linestyle='--')
axes[1].set_title('Residual Distribution')
axes[1].set_xlabel('Residual (USD)'); axes[1].set_ylabel('Count')

axes[2].scatter(true_close, pred_close, alpha=0.4, color='teal', s=15)
lims = [min(true_close.min(), pred_close.min()), max(true_close.max(), pred_close.max())]
axes[2].plot(lims, lims, 'r--', label='Perfect Prediction')
axes[2].set_title('Actual vs Predicted Price')
axes[2].set_xlabel('Actual Price ($)'); axes[2].set_ylabel('Predicted Price ($)')
axes[2].legend()

plt.tight_layout()
plt.show()

ret_rmse = np.sqrt(mean_squared_error(true_ret, pred_ret))
ret_r2   = r2_score(true_ret, pred_ret)
dir_acc_from_reg = accuracy_score(y_test_clf, (pred_ret > 0).astype(int))

print(f"Next-day RETURN RMSE : {ret_rmse:.5f}")
print(f"Next-day RETURN R^2  : {ret_r2:.4f}")
print(f"Direction accuracy implied by sign(predicted return): {dir_acc_from_reg:.2%}")


# 
# ## 7. Model 2 — LSTM Classifier (Up / Down Direction)
# 
# **Architecture**: a smaller stacked LSTM (48 -> 24 units) with L2
# regularization and dropout, ending in a single sigmoid neuron that outputs
# `P(next day is Up)`.
# 
# **Loss**: `binary_crossentropy` — the standard loss for binary
# classification, paired with `accuracy` and `AUC` metrics. The dataset is only
# mildly imbalanced (~53% Up / 47% Down), so no class weighting is needed.
# 

# In[14]:


clf_model = Sequential([
    Input(shape=(LOOKBACK, N_FEATURES)),
    LSTM(48, return_sequences=True, kernel_regularizer=l2(1e-4)),
    Dropout(0.3),
    LSTM(24, kernel_regularizer=l2(1e-4)),
    Dropout(0.3),
    Dense(8, activation='relu'),
    Dense(1, activation='sigmoid')   # P(next day close > today's close)
])

clf_model.compile(
    optimizer=Adam(learning_rate=0.0007),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

clf_model.summary()


# ### Train the Classification Model

# In[15]:


early_stop_clf = EarlyStopping(monitor='val_auc', mode='max', patience=15, restore_best_weights=True)
reduce_lr_clf  = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)

history_clf = clf_model.fit(
    X_train, y_train_clf,
    validation_data=(X_val, y_val_clf),
    epochs=60,
    batch_size=32,
    callbacks=[early_stop_clf, reduce_lr_clf],
    verbose=1
)


# ### Loss / Accuracy / AUC Curves — Classification Model

# In[16]:


fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

axes[0].plot(history_clf.history['loss'], label='Train Loss')
axes[0].plot(history_clf.history['val_loss'], label='Val Loss')
axes[0].set_title('Classifier — Loss Curve')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Binary Crossentropy')
axes[0].legend()

baseline = max(train_dir.mean(), 1 - train_dir.mean())
axes[1].plot(history_clf.history['accuracy'], label='Train Accuracy')
axes[1].plot(history_clf.history['val_accuracy'], label='Val Accuracy')
axes[1].axhline(baseline, color='gray', linestyle='--', label='Majority-class baseline')
axes[1].set_title('Classifier — Accuracy Curve')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
axes[1].legend()

axes[2].plot(history_clf.history['auc'], label='Train AUC')
axes[2].plot(history_clf.history['val_auc'], label='Val AUC')
axes[2].axhline(0.5, color='gray', linestyle='--', label='Random guessing')
axes[2].set_title('Classifier — AUC Curve')
axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('AUC')
axes[2].legend()

plt.tight_layout()
plt.show()


# 
# ### Confusion Matrix & Classification Report (Test Set)
# 
# We also compare against the **majority-class baseline** accuracy (always
# predicting the more common class) — a model only beating this baseline by a
# small margin is, realistically, the expected outcome for daily stock-direction
# prediction (markets are close to efficient at this horizon).
# 

# In[17]:


proba_test = clf_model.predict(X_test, verbose=0).ravel()
pred_test  = (proba_test > 0.5).astype(int)

acc = accuracy_score(y_test_clf, pred_test)
baseline_acc = max(y_test_clf.mean(), 1 - y_test_clf.mean())

print(f"Test accuracy                    : {acc:.4f}")
print(f"Majority-class baseline accuracy : {baseline_acc:.4f}")
print()
print(classification_report(y_test_clf, pred_test, target_names=['Down (0)', 'Up (1)']))

cm = confusion_matrix(y_test_clf, pred_test)
fig, ax = plt.subplots(figsize=(5, 4.5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Pred Down', 'Pred Up'],
            yticklabels=['True Down', 'True Up'], ax=ax)
ax.set_title('Confusion Matrix — Direction Prediction (Test Set)')
plt.tight_layout()
plt.show()


# ### ROC Curve

# In[18]:


fpr, tpr, thresholds = roc_curve(y_test_clf, proba_test)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
ax.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random guessing')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve — Next-Day Direction Prediction')
ax.legend()
plt.tight_layout()
plt.show()

print(f"ROC-AUC: {roc_auc:.4f}")


# 
# ### Direction Predictions Overlaid on the Price Chart
# 
# Green points = the model correctly called the direction of the move into that
# day; red points = it called it wrong.
# 

# In[19]:


correct = (pred_test == y_test_clf)

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(test_df['date'], test_df['close'], color='black', linewidth=1, label='Close Price', zorder=1)

ax.scatter(test_df['date'][correct], test_df['close'][correct],
           color='green', s=20, label='Direction Predicted Correctly', zorder=2)
ax.scatter(test_df['date'][~correct], test_df['close'][~correct],
           color='red', s=20, label='Direction Predicted Incorrectly', zorder=2)

ax.set_title('Next-Day Direction Predictions vs. Price (Test Set)', fontsize=13, fontweight='bold')
ax.set_xlabel('Date'); ax.set_ylabel('Close Price (USD)')
ax.legend()
plt.tight_layout()
plt.show()

print(f"Correctly classified days: {correct.sum()} / {len(correct)}  ({correct.mean():.1%})")


# 
# ## 8. Summary
# 
# - **Data**: 36 technical-indicator features per day, 60-day lookback windows,
#   chronological 70/15/15 train/val/test split with no look-ahead leakage.
# - **Regression model** (Huber loss): predicts the next-day return; price-level
#   reconstruction tracks the actual price closely (high R² driven mostly by
#   price persistence), while the *return-level* R² and direction-from-sign
#   accuracy are the more honest measures of skill.
# - **Classification model** (binary crossentropy): predicts Up/Down for the
#   next trading day. Compare its accuracy/AUC against the majority-class
#   baseline and 0.5 random-guess line above — daily direction prediction is a
#   notoriously hard, close-to-efficient-market problem, so an AUC modestly
#   above 0.5 already represents a (small) genuine edge.
# 
# ### Ideas for improvement
# - Predict multi-day-ahead direction (`return_5`-style horizon) instead of 1-day,
#   which tends to carry more signal.
# - Add an attention layer or use a Transformer-based sequence model.
# - Ensemble multiple LSTM seeds/architectures and average probabilities.
# - Walk-forward (rolling-origin) cross-validation instead of a single split.
# - Convert the probability output into a simple trading-signal backtest with
#   transaction costs to evaluate real-world usefulness.
# 
