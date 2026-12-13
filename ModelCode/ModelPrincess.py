import time
import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics import accuracy_score, log_loss, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from DataParsing.DataParser import DataParser


def build_multihot_csr(card_ids_16, card_to_idx):
    n_matches = card_ids_16.shape[0]
    n_cards = len(card_to_idx)

    keys = np.array(sorted(card_to_idx.keys()), dtype=np.int64)
    vals = np.array([card_to_idx[k] for k in keys], dtype=np.int32)

    flat_ids = card_ids_16.ravel().astype(np.int64)
    mapped = vals[np.searchsorted(keys, flat_ids)].reshape(n_matches, 16)

    # Offset Player 2's card indices by +n_cards
    mapped[:, 8:] += n_cards

    # Construct CSR directly (16 non-zeros per row, no Python loops)
    indices = mapped.ravel().astype(np.int32)
    indptr = np.arange(0, 16 * n_matches + 1, 16, dtype=np.int32)
    data = np.ones(16 * n_matches, dtype=np.float32)

    return csr_matrix((data, indices, indptr), shape=(n_matches, 2 * n_cards))

parser = DataParser(Trophies=True, Features=True, OneHot=True)

X_ids_raw = np.memmap("X_training_validation_OneHot.memmap", dtype=np.int32, mode="r", shape=(parser.n, parser.m))
y_raw = np.memmap("y_score_OneHot.memmap", dtype=np.float32, mode="r", shape=(parser.n, 2))

y = (y_raw[:, 0] > y_raw[:, 1]).astype(int)

all_zeros_mask = np.all(X_ids_raw == 0, axis=1)
X_ids = X_ids_raw[~all_zeros_mask]
y = y[~all_zeros_mask]

train_threshold = int(len(X_ids) * 0.8)
X_train_ids, X_val_ids = X_ids[:train_threshold], X_ids[train_threshold:]
y_train, y_val = y[:train_threshold], y[train_threshold:]

# 2. Build vocabulary from training data and construct sparse matrices
unique_cards = np.unique(X_train_ids)
card_to_idx = {int(cid): idx for idx, cid in enumerate(unique_cards)}

print("Vocab size:", len(card_to_idx))
print("Sample keys:", sorted(card_to_idx.keys())[:6])

X_train_csr = build_multihot_csr(X_train_ids, card_to_idx)
X_val_csr = build_multihot_csr(X_val_ids, card_to_idx)

t0 = time.perf_counter()

mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    batch_size=8192,
    early_stopping=True,
    n_iter_no_change=5,   
    verbose=True,
    random_state=42,
)
mlp.fit(X_train_csr, y_train)

elapsed = time.perf_counter() - t0

# 4. Evaluate on validation set
val_preds = mlp.predict(X_val_csr).astype(int)
val_probs = mlp.predict_proba(X_val_csr)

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

print(f"\n{'Model':>14} | {'Val Acc':>8} | {'Val LogLoss':>11} | {'Macro Prec':>10} | {'Macro Rec':>9} | {'Win Acc':>8} | {'Win Acc (Prob)':>14} | {'Time (s)':>8}")
print("-" * 104)
print(f"{'Multi-Hot MLP':>14} | {acc:>8.4f} | {loss:>11.4f} | {macro_prec:>10.4f} | {macro_rec:>9.4f} | {win_acc_argmax:>8.4f} | {win_acc_prob:>14.4f} | {elapsed:>8.1f}")

joblib.dump({"card_to_idx": card_to_idx, "mlp": mlp}, "ModelPrincess.joblib")