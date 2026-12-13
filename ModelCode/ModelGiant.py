import time
import joblib
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from DataParsing.DataParser import DataParser
from sklearn.metrics import accuracy_score, log_loss, precision_score, recall_score
percent_for_train = 0.8
parser = DataParser(Trophies=True, Features=True)

X = np.memmap('X_data_training_validation.memmap', dtype=np.float32, mode='r', shape=(parser.n, parser.m))
y = np.memmap('y_score_data.memmap', dtype=np.float32, mode='r', shape=(parser.n,2))
y = ((y[:, 0] * 4) + y[:, 1])
X = np.column_stack((X[:, :8], X[:, 8:16]))

all_zeros_mask = np.all(X == 0, axis=1)
X = X[~all_zeros_mask]
y = y[~all_zeros_mask]
train_threshold = int(len(X) * 0.8)
d1 = X[:, :8]
d2 = X[:, 8:16]

y_train = y[:train_threshold]
y_val = y[train_threshold:]

d1_train = d1[:train_threshold]
d2_train = d2[:train_threshold]

d1_val = d1[train_threshold:]
d2_val = d2[train_threshold:]
scaler = StandardScaler()
train_decks_scaled = scaler.fit_transform(np.vstack([d1_train, d2_train]))

d1_train_s = scaler.transform(d1_train)
d2_train_s = scaler.transform(d2_train)
d1_val_s = scaler.transform(d1_val)
d2_val_s = scaler.transform(d2_val)


k_values = [4, 8, 16, 32, 64]
results = []

best_loss = float("inf")
best_bundle = None

print(f"{'k':>4} | {'Val Acc':>8} | {'Val LogLoss':>11} | {'Macro Prec':>10} | {'Macro Rec':>9} | {'Time (s)':>8}")
print("-" * 66)

for k in k_values:
    t0 = time.perf_counter()

    kmeans = MiniBatchKMeans(n_clusters=k, batch_size=4096, random_state=42)
    kmeans.fit(train_decks_scaled)

    X_train_ids = np.column_stack([kmeans.predict(d1_train_s), kmeans.predict(d2_train_s)])
    X_val_ids = np.column_stack([kmeans.predict(d1_val_s), kmeans.predict(d2_val_s)])

    mlp_pipeline = Pipeline([
        ("ohe", OneHotEncoder(categories=[range(k), range(k)], sparse_output=True)),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            batch_size=8192,      
            early_stopping=True,
            verbose=True,
            random_state=42,
            )),
    ])

    mlp_pipeline.fit(X_train_ids, y_train)

    val_preds = mlp_pipeline.predict(X_val_ids)
    val_probs = mlp_pipeline.predict_proba(X_val_ids)

    acc = accuracy_score(y_val, val_preds)
    loss = log_loss(y_val, val_probs, labels=mlp_pipeline.classes_)
    macro_prec = precision_score(y_val, val_preds, average="macro", zero_division=0)
    macro_rec = recall_score(y_val, val_preds, average="macro", zero_division=0)
    elapsed = time.perf_counter() - t0
    

    results.append({
        "k": k,
        "val_acc": acc,
        "val_log_loss": loss,
        "macro_prec": macro_prec,
        "macro_rec": macro_rec,
        "time_s": elapsed,
    })
    print(f"{k:>4} | {acc:>8.4f} | {loss:>11.4f} | {macro_prec:>10.4f} | {macro_rec:>9.4f} | {elapsed:>8.1f}")
    
    if loss < best_loss:
        best_loss = loss
        best_bundle = {
            "k": k,
            "scaler": scaler,
            "kmeans": kmeans,
            "mlp_pipeline": mlp_pipeline,
        }
print(f"\nBest k by validation log-loss: {best_bundle['k']} ({best_loss:.4f})")
joblib.dump(best_bundle, "ModelGiant.joblib")