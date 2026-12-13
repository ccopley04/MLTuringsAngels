import joblib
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
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight

def evaluate_16class_grid(model, X_test_scaled, Y_test):
  y_pred = model.predict(X_test_scaled).astype(int)
  y_true = Y_test.astype(int).ravel()

  exact_accuracy = accuracy_score(y_true, y_pred)

  print("==========================================")
  print("--- 16-CLASS GRID EVALUATION ---")
  print("==========================================")
  print(f"Exact Grid Accuracy: {exact_accuracy:.4f}")

  target_names = [f"({i//4}, {i%4})" for i in range(16)]
  all_labels = list(range(16))


  y_prob = model.predict_proba(X_test_scaled)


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

  win_classes = [i for i in range(16) if (i // 4) > (i % 4)]

  y_true_win = np.isin(y_true, win_classes).astype(int)
  y_pred_win = np.isin(y_pred, win_classes).astype(int)

  print("\n--- DERIVED MACRO WIN/LOSS ACCURACY ---")
  print(f"Win/Loss Accuracy: {accuracy_score(y_true_win, y_pred_win):.4f}")

  return cm_df


def generate_report_visuals_16class(model, X_test_scaled, Y_test):
  y_pred = model.predict(X_test_scaled).astype(int)
  y_true_classes = Y_test.astype(int).ravel()
  all_labels = list(range(16))
  target_names = [f"({i//4}, {i%4})" for i in range(16)]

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

model = joblib.load("ModelBarbarian.joblib")

parser = DataParser(Trophies=True, Features=True, Data="TestingRawData")
X_test = np.memmap('X_data_testing.memmap', dtype=np.float32, mode='r', shape=(parser.n, parser.m))
y_test = np.memmap('y_score_data_testing.memmap', dtype=np.float32, mode='r', shape=(parser.n,2))
y_test = ((y_test[:, 0] * 4) + y_test[:, 1]).reshape(-1, 1)
X_test = (X_test[:, 16] - X_test[:, 17]).reshape(-1, 1)

all_zeros_mask = np.all(X_test == 0, axis=1)
X_test = X_test[~all_zeros_mask]
y_test = y_test[~all_zeros_mask]

print(X_test.shape, y_test.shape)

print("Testing Results")
evaluate_16class_grid(model, X_test, y_test)

generate_report_visuals_16class(model, X_test, y_test)