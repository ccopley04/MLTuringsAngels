from DataParser import DataParser
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import joblib
import pandas as pd
import math
import seaborn as sns
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    mean_absolute_error, 
    mean_squared_error, 
    accuracy_score, 
    roc_auc_score,
    roc_curve, 
    auc
)
import matplotlib.pyplot as plt

def round_abs_keep_sign(x, n=0):
    """Rounds the absolute value of x to n decimal places, keeping x's original sign."""
    signs = np.sign(x)
    abs_value = np.abs(x)
    return np.ceil(abs_value) * signs

def evaluate_trophy_baseline(model, X_test_scaled, Y_test):
    test_preds = model.predict(X_test_scaled)
    y_true = Y_test.astype(int).ravel()
    

    y_pred_rounded = np.clip(round_abs_keep_sign(test_preds), -3, 3).astype(int)
    
    mae = mean_absolute_error(y_true, y_pred_rounded)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred_rounded))
    exact_accuracy = accuracy_score(y_true, y_pred_rounded)
    
    print("==========================================")
    print("--- 1. TOWER DIFFERENTIAL EVALUATION ---")
    print("==========================================")
    print(f"Exact Match Accuracy:    {exact_accuracy:.4f}")
    print(f"Mean Absolute Error:     {mae:.4f}")
    print(f"Root Mean Squared Error: {rmse:.4f}")
    print(f"Model Coefficient:       {model.coef_[0]:.6f}")
    print(f"Model Intercept:         {model.intercept_:.6f}\n")
    
    target_names = ['-3 (Loss)', '-2', '-1', '0 (Tie)', '+1', '+2', '+3 (Win)']
    print("--- 7-CLASS CLASSIFICATION REPORT ---")
    print(classification_report(y_true, y_pred_rounded, labels=[-3, -2, -1, 0, 1, 2, 3], target_names=target_names, zero_division=0))
    
    cm = confusion_matrix(y_true, y_pred_rounded, labels=[-3, -2, -1, 0, 1, 2, 3])
    cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
    print("--- CONFUSION MATRIX ---")
    print(cm_df)

    y_pred_binary = (test_preds > 0).astype(int)
    y_true_binary = (y_true > 0).astype(int)
    
    binary_accuracy = accuracy_score(y_true_binary, y_pred_binary)
    binary_auc = roc_auc_score(y_true_binary, test_preds)
    
    print("\n==========================================")
    print("--- 2. MACRO BINARY WIN/LOSS EVALUATION ---")
    print("==========================================")
    print(f"Binary Win/Loss Accuracy: {binary_accuracy:.4f}")
    print(f"Binary ROC-AUC:           {binary_auc:.4f}\n")
    
    print("--- BINARY CLASSIFICATION REPORT ---")
    print(classification_report(y_true_binary, y_pred_binary, target_names=['Player 2 Win', 'Player 1 Win']))
    
    return cm_df

def generate_report_visuals(model, X_test_scaled, Y_test):
    test_preds = model.predict(X_test_scaled)
    y_true_classes = Y_test.astype(int).ravel()
    
    y_true_binary = (y_true_classes > 0).astype(int)
    fpr, tpr, thresholds = roc_curve(y_true_binary, test_preds)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guessing (AUC = 0.5000)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate (Recall)', fontsize=12)
    plt.title('ROC Curve: Trophy-Only Win/Loss Classification', fontsize=14)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig('trophy_model_roc_curve.png', dpi=300)
    plt.show()
    y_pred_rounded = np.clip(round_abs_keep_sign(test_preds), -3, 3).astype(int)
    labels = [-3, -2, -1, 1, 2, 3] # Excluding tie if filtered, or include 0 if present
    target_names = ['-3', '-2', '-1', '+1', '+2', '+3']
    
    cm = confusion_matrix(y_true_classes, y_pred_rounded, labels=[-3, -2, -1, 0, 1, 2, 3])
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues', 
                xticklabels=['-3', '-2', '-1', '0', '+1', '+2', '+3'],
                yticklabels=['-3', '-2', '-1', '0', '+1', '+2', '+3'])
    plt.xlabel('Predicted Tower Difference', fontsize=12)
    plt.ylabel('Actual Tower Difference', fontsize=12)
    plt.title('Confusion Matrix: Regression Collapse on Tower Margins', fontsize=14)
    plt.tight_layout()
    plt.savefig('trophy_model_confusion_matrix.png', dpi=300)
    plt.show()


percent_for_train = 0.8
parser = DataParser(Trophies=True)

X = np.memmap('X_data_trophies.memmap', dtype=np.float32, mode='r', shape=(parser.n, parser.m))
y = np.memmap('y_data.memmap', dtype=np.float32, mode='r', shape=(parser.n,))

X = X[:, 0] - X[:, 1]

print(X.shape)
print(y.shape)
train_threshold = int(len(X) * 0.8)

scaler_x = StandardScaler()

X_train, Y_train = X[:train_threshold], y[:train_threshold]
Y_train = Y_train.astype(int).ravel()

X_train_scaled = scaler_x.fit_transform(X_train.reshape(-1, 1))

print("Begin Training")
model = LinearRegression()
non_tie_mask = (Y_train != 0)
X_train_scaled = X_train_scaled[non_tie_mask]
Y_train = Y_train[non_tie_mask]
model.fit(X_train_scaled, Y_train)


print("Training Results")
evaluate_trophy_baseline(model, X_train_scaled, Y_train)
X_test, Y_test = X[train_threshold:], y[train_threshold:]
Y_test = Y_test.astype(int).ravel()
X_test_scaled = scaler_x.transform(X_test.reshape(-1,1))

print("Testing Results")
evaluate_trophy_baseline(model, X_test_scaled, Y_test)

generate_report_visuals(model, X_test_scaled, Y_test)
joblib.dump(model, 'model_3_5.joblib')
print("Model successfully saved!")
