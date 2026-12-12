import json
import joblib
import numpy as np
from DataParser import DataParser
from scipy.sparse import csr_matrix
from sklearn.metrics import accuracy_score, log_loss, precision_score, recall_score

giant = joblib.load("ModelGiant.joblib")

prince = joblib.load("ModelPrince.joblib")

princess = joblib.load("ModelPrincess.joblib")
'''
parser = DataParser(Trophies=True, Features=True, OneHot=True, Data="TestingRawDatA")
parser.parse_data("X_testing_OneHot.memmap", "y_score_testing_OneHot.memmap")

parser_2 = DataParser(Trophies=True, Features=True, OneHot=False, Data="TestingRawDatA")
parser_2.parse_data("X_data_testing.memmap", "y_score_data_testing.memmap")
'''
X_raw_features = np.memmap("X_data_testing.memmap", dtype=np.float32, mode="r").reshape(-1, 18)
y_raw_features = np.memmap("y_score_data_testing.memmap", dtype=np.float32, mode="r").reshape(-1, 2)

y_test = ((y_raw_features[:, 0] * 4) + y_raw_features[:, 1]).astype(int)

X_16 = np.column_stack((X_raw_features[:, :8], X_raw_features[:, 8:16]))
non_empty = ~np.all(X_16 == 0, axis=1)

X_16 = X_16[non_empty]
y_test = y_test[non_empty]

X_raw_onehot = np.memmap("X_testing_OneHot.memmap", dtype=np.int32, mode="r").reshape(-1, 16)
X_raw_onehot = X_raw_onehot[non_empty]

assert len(X_raw_onehot) == len(X_16)

# Giant First
scalar = giant["scaler"]
kmeans = giant["kmeans"]

deck_1 = X_16[:, :8]
deck_2 = X_16[:, 8:16]

deck_1 = scalar.transform(deck_1)
deck_2 = scalar.transform(deck_2)

X_val_ids = np.column_stack([kmeans.predict(deck_1), kmeans.predict(deck_2)])
val_preds = giant["mlp_pipeline"].predict(X_val_ids)
val_probs = giant["mlp_pipeline"].predict_proba(X_val_ids)

acc = accuracy_score(y_test, val_preds)
loss = log_loss(y_test, val_probs, labels=giant["mlp_pipeline"].classes_)
macro_prec = precision_score(y_test, val_preds, average="macro", zero_division=0)
macro_rec = recall_score(y_test, val_preds, average="macro", zero_division=0)
with open("results.txt", "w", encoding="utf-8") as file:
    file.write("Giant Testing Results\n")
    file.write(f"Exact Accuracy | Log-Loss | Macro-Precision | Macro-Recall\n")
    file.write(f"{acc:>8.4f} | {loss:>11.4f} | {macro_prec:>10.4f} | {macro_rec:>9.4f}\n")
print("Giant Testing Results")
print(f"{acc:>8.4f} | {loss:>11.4f} | {macro_prec:>10.4f} | {macro_rec:>9.4f}")

# Prince Second
deck_1 = X_16[:, :8]
deck_2 = X_16[:, 8:16]

deck_1 = prince["scaler"].transform(deck_1)
deck_2 = prince["scaler"].transform(deck_2)
scaled_X = np.hstack([deck_1, deck_2]).astype(np.float32)


val_preds = prince["mlp"].predict(scaled_X).astype(int)
val_probs = prince["mlp"].predict_proba(scaled_X)


acc = accuracy_score(y_test, val_preds)
loss = log_loss(y_test, val_probs, labels=prince["mlp"].classes_)
macro_prec = precision_score(y_test, val_preds, average="macro", zero_division=0)
macro_rec = recall_score(y_test, val_preds, average="macro", zero_division=0)
with open("results.txt", "a", encoding="utf-8") as file:
    file.write("Prince Testing Results\n")
    file.write(f"Exact Accuracy | Log-Loss | Macro-Precision | Macro-Recall\n")
    file.write(f"{acc:>8.4f} | {loss:>11.4f} | {macro_prec:>10.4f} | {macro_rec:>9.4f}\n")
print("Prince Testing Results")
print(f"{acc:>8.4f} | {loss:>11.4f} | {macro_prec:>10.4f} | {macro_rec:>9.4f}")

# Princess Third
n = X_raw_onehot.shape[0]
num_of_cards = len(princess["card_to_idx"])
keys = np.array(sorted(princess["card_to_idx"].keys()), dtype=np.int64)
vals = np.array([princess["card_to_idx"][k] for k in keys], dtype=np.int32)

mapped = vals[np.searchsorted(keys, X_raw_onehot.ravel().astype(np.int64))].reshape(n, 16)

mapped[:, 8:] += num_of_cards

indices = mapped.ravel().astype(np.int32)
indptr = np.arange(0, 16 * n + 1, 16, dtype=np.int32)
data = np.ones(16 * n, dtype=np.float32)

X_test_onehot = csr_matrix((data, indices, indptr), shape=(n, 2 * num_of_cards)) 

val_preds = princess["mlp"].predict(X_test_onehot).astype(int)
val_probs = princess["mlp"].predict_proba(X_test_onehot)

acc = accuracy_score(y_test, val_preds)
loss = log_loss(y_test, val_probs, labels=princess["mlp"].classes_)
macro_prec = precision_score(y_test, val_preds, average="macro", zero_division=0)
macro_rec = recall_score(y_test, val_preds, average="macro", zero_division=0)
with open("results.txt", "a", encoding="utf-8") as file:
    file.write("Princess Testing Results\n")
    file.write(f"Exact Accuracy | Log-Loss | Macro-Precision | Macro-Recall\n")
    file.write(f"{acc:>8.4f} | {loss:>11.4f} | {macro_prec:>10.4f} | {macro_rec:>9.4f}\n")

# Test Disagreements between models
batch_size = 50_000
n_samples = len(y_test)

counts_1 = {
    "total_tested": int(n_samples),
    "giant_wrong_prince_right": 0,
    "prince_wrong_giant_right": 0,
    "both_right": 0,
    "both_wrong": 0,
}

counts_2 = {
    "total_tested": int(n_samples),
    "prince_wrong_princess_right": 0,
    "princess_wrong_prince_right": 0,
    "both_right": 0,
    "both_wrong": 0,
}

for start in range(0, n_samples, batch_size):
    end = min(start + batch_size, n_samples)

    deck_1_batch = X_16[start:end, :8]
    deck_2_batch = X_16[start:end, 8:16]
    y_batch = y_test[start:end]

    gaint_deck_1_batch = giant["scaler"].transform(deck_1_batch)
    gaint_deck_2_batch = giant["scaler"].transform(deck_2_batch)
    gaint_ids = np.column_stack([giant["kmeans"].predict(gaint_deck_1_batch), giant["kmeans"].predict(gaint_deck_2_batch)])

    giant_preds = giant["mlp_pipeline"].predict(gaint_ids).astype(int)

    prince_deck_1_batch = prince["scaler"].transform(deck_1_batch)
    prince_deck_2_batch = prince["scaler"].transform(deck_2_batch)
    prince_input = np.hstack([prince_deck_1_batch, prince_deck_2_batch]).astype(np.float32)
    prince_preds = prince["mlp"].predict(prince_input).astype(int)

    princess_input = X_raw_onehot[start:end, :]

    n = princess_input.shape[0]
    num_of_cards = len(princess["card_to_idx"])
    keys = np.array(sorted(princess["card_to_idx"].keys()), dtype=np.int64)
    vals = np.array([princess["card_to_idx"][k] for k in keys], dtype=np.int32)

    mapped = vals[np.searchsorted(keys, princess_input.ravel().astype(np.int64))].reshape(n, 16)

    mapped[:, 8:] += num_of_cards

    indices = mapped.ravel().astype(np.int32)
    indptr = np.arange(0, 16 * n + 1, 16, dtype=np.int32)
    data = np.ones(16 * n, dtype=np.float32)

    X_test_onehot = csr_matrix((data, indices, indptr), shape=(n, 2 * num_of_cards)) 

    princess_preds = princess["mlp"].predict(X_test_onehot).astype(int)

    giant_correct = giant_preds == y_batch
    prince_correct = prince_preds == y_batch
    princess_correct = princess_preds == y_batch
    counts_1["giant_wrong_prince_right"] += int(np.sum((~giant_correct) & prince_correct))
    counts_1["prince_wrong_giant_right"] += int(np.sum(giant_correct & (~prince_correct)))
    counts_1["both_right"] += int(np.sum(giant_correct & prince_correct))
    counts_1["both_wrong"] += int(np.sum((~giant_correct) & (~prince_correct)))

    counts_2["prince_wrong_princess_right"] += int(np.sum((~prince_correct) & princess_correct))
    counts_2["princess_wrong_prince_right"] += int(np.sum(prince_correct & (~princess_correct)))
    counts_2["both_right"] += int(np.sum(prince_correct & princess_correct))
    counts_2["both_wrong"] += int(np.sum((~prince_correct) & (~princess_correct)))

with open("giant_vs_prince_results.json", "w", encoding="utf-8") as f:
    json.dump(counts_1, f, indent=2)
print(json.dumps(counts_1, indent=2))

with open("prince_vs_princess_results.json", "w", encoding="utf-8") as f:
    json.dump(counts_2, f, indent=2)
print(json.dumps(counts_2, indent=2))