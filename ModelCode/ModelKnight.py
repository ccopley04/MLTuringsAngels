import joblib
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from DataParsing.DataParser import DataParser
import numpy as np


percent_for_train = 0.8
parser = DataParser(Trophies=True, Features=True)
X = np.memmap('X_data_training_validation.memmap', dtype=np.float32, mode='r', shape=(parser.n, parser.m))
X = np.column_stack((X[:, :8], X[:, 8:16]))

all_zeros_mask = np.all(X == 0, axis=1)
X = X[~all_zeros_mask]
train_threshold = int(len(X) * 0.8)
X_train = X[:train_threshold]

''''
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("kmeans", KMeans(n_clusters=2, random_state=42)),
])

pipeline.fit(X)
joblib.dump(pipeline, "ModelKnight.joblib")
'''

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)

k_values = range(1, 20)
inertias = []

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(k_values, inertias, marker="o")
plt.title("Elbow Method for Optimal k")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia (WCSS)")
plt.xticks(k_values)
plt.grid(True)
plt.show()