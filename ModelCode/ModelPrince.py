import time
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, log_loss, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from DataParser import DataParser
percent_for_train = 0.8
parser = DataParser(Trophies=True, Features=True)

X_raw = np.memmap("X_data_training_validation.memmap", dtype=np.float32, mode="r", shape=(parser.n, parser.m))
y_raw = np.memmap("y_score_data.memmap", dtype=np.float32, mode="r", shape=(parser.n, 2))

y = ((y_raw[:, 0] * 4) + y_raw[:, 1]).astype(int)
X = np.column_stack((X_raw[:, :8], X_raw[:, 8:16]))

all_zeros_mask = np.all(X == 0, axis=1)
X = X[~all_zeros_mask]
y = y[~all_zeros_mask]

d1 = X[:, :8]
d2 = X[:, 8:16]

train_threshold = int(len(X) * percent_for_train)
y_train, y_val = y[:train_threshold], y[train_threshold:]
d1_train, d1_val = d1[:train_threshold], d1[train_threshold:]
d2_train, d2_val = d2[:train_threshold], d2[train_threshold:]

scaler = StandardScaler()
scaler.fit(np.vstack([d1_train, d2_train]))

X_train_s = np.hstack([scaler.transform(d1_train), scaler.transform(d2_train)]).astype(np.float32)
X_val_s = np.hstack([scaler.transform(d1_val), scaler.transform(d2_val)]).astype(np.float32)

t0 = time.perf_counter()

mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    batch_size=8192,
    early_stopping=True,
    verbose=True,
    random_state=42,
)
mlp.fit(X_train_s, y_train)

elapsed = time.perf_counter() - t0

val_preds = mlp.predict(X_val_s).astype(int)
val_probs = mlp.predict_proba(X_val_s)

acc = accuracy_score(y_val, val_preds)
loss = log_loss(y_val, val_probs, labels=mlp.classes_)
macro_prec = precision_score(y_val, val_preds, average="macro", zero_division=0)
macro_rec = recall_score(y_val, val_preds, average="macro", zero_division=0)

true_p1_win = (y_val // 4) > (y_val % 4)
win_acc_argmax = accuracy_score(true_p1_win, (val_preds // 4) > (val_preds % 4))

classes = mlp.classes_.astype(int)
p1_win_mask = (classes // 4) > (classes % 4)
p1_win_prob = val_probs[:, p1_win_mask].sum(axis=1)
win_acc_prob = accuracy_score(true_p1_win, p1_win_prob > 0.5)

print(f"\n{'Model':>12} | {'Val Acc':>8} | {'Val LogLoss':>11} | {'Macro Prec':>10} | {'Macro Rec':>9} | {'Win Acc':>8} | {'Win Acc (Prob)':>14} | {'Time (s)':>8}")
print("-" * 102)
print(f"{'Raw Features':>12} | {acc:>8.4f} | {loss:>11.4f} | {macro_prec:>10.4f} | {macro_rec:>9.4f} | {win_acc_argmax:>8.4f} | {win_acc_prob:>14.4f} | {elapsed:>8.1f}")

joblib.dump({"scaler": scaler, "mlp": mlp}, "ModelPrince.joblib")