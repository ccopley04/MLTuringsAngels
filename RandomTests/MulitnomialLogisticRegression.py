from DataParsing.DataParser import DataParser
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    mean_absolute_error, 
    mean_squared_error, 
    accuracy_score, 
    roc_auc_score,
    roc_curve, 
    auc,
    log_loss
)
from sklearn.metrics import accuracy_score, log_loss, precision_score, recall_score
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight

def evaluate_16class_grid(model, X_test_scaled, Y_test):
  # 1. Generate discrete class predictions (0 to 15)
  y_pred = model.predict(X_test_scaled).astype(int)
  y_true = Y_test.astype(int).ravel()

  exact_accuracy = accuracy_score(y_true, y_pred)

  print("==========================================")
  print("--- 16-CLASS GRID EVALUATION ---")
  print("==========================================")
  print(f"Exact Grid Accuracy: {exact_accuracy:.4f}")

  # Generate labels for all 16 joint states (P1 crowns, P2 crowns)
  target_names = [f"({i//4}, {i%4})" for i in range(16)]
  all_labels = list(range(16))

  # Get probability matrix for all 16 classes
  y_prob = model.predict_proba(X_test_scaled)

  # Compute multi-class log loss safely
  loss = log_loss(y_true, y_prob, labels=model.classes_)
  print(f"Log Loss: {loss:.4f}")

  print("\n--- 16-CLASS CLASSIFICATION REPORT ---")
  print(
      classification_report(
          y_true,
          y_pred,
          labels=all_labels,
          target_names=target_names,
          zero_division=0,
      )
  )

  cm = confusion_matrix(y_true, y_pred, labels=all_labels)
  cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)

  print("\n--- CONFUSION MATRIX (16x16) ---")
  print(cm_df)

  # ==========================================
  # Projected Macro Win/Loss Evaluation
  # ==========================================
  # Win = P1 crowns > P2 crowns -> (i//4 > i%4)
  win_classes = [i for i in range(16) if (i // 4) > (i % 4)]

  y_true_win = np.isin(y_true, win_classes).astype(int)
  y_pred_win = np.isin(y_pred, win_classes).astype(int)
  acc = accuracy_score(y_true, y_pred)
  macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
  macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
  with open("results.txt", "a", encoding="utf-8") as file:
    file.write("Barbarian Testing Results\n")
    file.write(f"Exact Accuracy | Win/Loss Accuracy | Macro-Precision | Macro-Recall\n")
    file.write(f"{acc:>8.4f} | {accuracy_score(y_true_win, y_pred_win):>11.4f} | {macro_prec:>10.4f} | {macro_rec:>9.4f}\n")

  return cm_df


def generate_report_visuals_16class(model, X_test_scaled, Y_test):
  y_pred = model.predict(X_test_scaled).astype(int)
  y_true_classes = Y_test.astype(int).ravel()
  all_labels = list(range(16))
  target_names = [f"({i//4}, {i%4})" for i in range(16)]

  # --- CONFUSION MATRIX HEATMAP ---
  cm = confusion_matrix(y_true_classes, y_pred, labels=all_labels)

  plt.figure(figsize=(10, 8))
  sns.heatmap(
      cm,
      annot=True,
      fmt=",d",
      cmap="Blues",
      xticklabels=target_names,
      yticklabels=target_names,
  )
  plt.xlabel("Predicted Joint Score (P1, P2)", fontsize=12)
  plt.ylabel("Actual Joint Score (P1, P2)", fontsize=12)
  plt.title(
      "Confusion Matrix: 16-Class Joint Grid Multinomial Logistic Regression",
      fontsize=14,
  )
  plt.xticks(rotation=45)
  plt.yticks(rotation=0)
  plt.tight_layout()
  plt.savefig("multinomial_16class_confusion_matrix.png", dpi=300)
  plt.show()

percent_for_train = 0.8
parser = DataParser(Trophies=True, Features=True)

X = np.memmap('X_data_training_validation.memmap', dtype=np.float32, mode='r', shape=(parser.n, parser.m))
y = np.memmap('y_score_data.memmap', dtype=np.float32, mode='r', shape=(parser.n,2))
y = ((y[:, 0] * 4) + y[:, 1]).reshape(-1, 1)
X = (X[:, 16] - X[:, 17]).reshape(-1, 1)

all_zeros_mask = np.all(X == 0, axis=1)
X = X[~all_zeros_mask]
y = y[~all_zeros_mask]
train_threshold = int(len(X) * 0.8)
scaler_x = StandardScaler()

X_train, Y_train = X[:train_threshold], y[:train_threshold]
Y_train = Y_train.astype(int).ravel()
print(X_train.shape, Y_train.shape)

X_train_scaled = scaler_x.fit_transform(X_train)

print("Begin Training")

# Pass into model
model = LogisticRegression(
    solver='lbfgs', max_iter=1000
)
'''''
non_tie_mask = (Y_train != 0)
X_train_scaled = X_train_scaled[non_tie_mask]
Y_train = Y_train[non_tie_mask]
'''''
model.fit(X_train_scaled, Y_train)
X_test, Y_test = X[train_threshold:], y[train_threshold:]
Y_test = Y_test.astype(int).ravel()

print(X_test.shape, Y_test.shape)
# Transform your test set using the train parameters (crucial to prevent data leakage)
X_test_scaled = scaler_x.transform(X_test.reshape(-1,1))

print("Validation Results")
evaluate_16class_grid(model, X_test_scaled, Y_test)

generate_report_visuals_16class(model, X_test_scaled, Y_test)
joblib.dump(model, 'ModelBarbarian.joblib')
print("Model successfully saved!")


parser = DataParser(Trophies=True, Features=True, Data="TestingRawData")
X_test = np.memmap('X_data_testing.memmap', dtype=np.float32, mode='r', shape=(parser.n, parser.m))
y_test = np.memmap('y_score_data_testing.memmap', dtype=np.float32, mode='r', shape=(parser.n,2))
y_test = ((y[:, 0] * 4) + y[:, 1]).reshape(-1, 1)
X_test = (X[:, 16] - X[:, 17]).reshape(-1, 1)

all_zeros_mask = np.all(X_test == 0, axis=1)
X_test = X_test[~all_zeros_mask]
y_test = y_test[~all_zeros_mask]

print(X_test.shape, y_test.shape)

X_test_scaled = scaler_x.transform(X_test.reshape(-1,1))
print("Testing Results")
evaluate_16class_grid(model, X_test_scaled, Y_test)


generate_report_visuals_16class(model, X_test_scaled, Y_test)