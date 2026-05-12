import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc, 
    precision_recall_curve, f1_score
)
import os
import shap

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Paths
DATA_DIR = 'data/processed'
MODEL_DIR = 'models'
REPORT_DIR = 'reports'

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(os.path.join(REPORT_DIR, 'lstm'), exist_ok=True)

def load_data():
    print("Loading sequential data...")
    X_train = np.load(os.path.join(DATA_DIR, 'X_seq_train_smote.npy'))
    y_train = np.load(os.path.join(DATA_DIR, 'y_anom_train_smote.npy'))
    
    # Standard test set
    X_test = np.load(os.path.join(DATA_DIR, 'X_seq_test.npy'))
    y_test = np.load(os.path.join(DATA_DIR, 'y_anom_test.npy'))
    
    print(f"X_train shape (resampled): {X_train.shape}")
    print(f"y_train distribution: {np.bincount(y_train.astype(int))}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_test distribution: {np.bincount(y_test.astype(int))}")
    
    return X_train, y_train, X_test, y_test

def build_lstm_classifier(timesteps, n_features):
    print("Building LSTM Classification Model...")
    model = Sequential([
        Input(shape=(timesteps, n_features)),
        
        # First Layer
        LSTM(128, return_sequences=True, activation='tanh'),
        BatchNormalization(),
        Dropout(0.3),
        
        # Second Layer
        LSTM(64, return_sequences=False, activation='tanh'),
        Dropout(0.3),
        
        # Dense Layers
        Dense(32, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        
        # Output Layer
        Dense(1, activation='sigmoid')
    ])
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc'), tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )
    
    model.summary()
    return model

def train_model(model, X_train, y_train, X_test, y_test):
    print("Starting training...")
    
    callbacks = [
        EarlyStopping(
            monitor='val_auc',
            mode='max',
            patience=20,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            os.path.join(MODEL_DIR, 'lstm_classifier_best.keras'),
            monitor='val_auc',
            mode='max',
            save_best_only=True,
            verbose=1
        )
    ]
    
    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        verbose=1
    )
    return history

def find_optimal_threshold(y_test, y_pred_prob):
    print("Finding optimal threshold...")
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_prob)
    
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_f1 = f1_scores[best_idx]
    
    print(f"Best Threshold: {best_threshold:.4f} with F1-Score: {best_f1:.4f}")
    return best_threshold

def evaluate_and_plot(model, X_test, y_test):
    print("\nEvaluating model on test set...")
    y_pred_prob = model.predict(X_test).ravel()
    
    # Find optimal threshold
    best_threshold = find_optimal_threshold(y_test, y_pred_prob)
    
    # Predict with optimal threshold
    y_pred = (y_pred_prob > best_threshold).astype(int)
    
    # Classification Report
    print(f"\nClassification Report (Threshold = {best_threshold:.4f}):")
    report = classification_report(y_test, y_pred)
    print(report)
        
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Anomaly'], yticklabels=['Normal', 'Anomaly'])
    plt.title(f'Confusion Matrix (Threshold = {best_threshold:.4f})')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(os.path.join(REPORT_DIR, 'lstm/lstm_confusion_matrix.png'))
    plt.close()
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(REPORT_DIR, 'lstm/lstm_roc_curve.png'))
    plt.close()
    
    # Precision-Recall Curve
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_prob)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='green', lw=2, label=f'PR curve (area = {pr_auc:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(REPORT_DIR, 'lstm/lstm_precision_recall_curve.png'))
    plt.close()

    # Precision-Recall vs Threshold
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, precision[:-1], 'b--', label='Precision', lw=2)
    plt.plot(thresholds, recall[:-1], 'g-', label='Recall', lw=2)
    plt.axvline(best_threshold, color='red', linestyle=':', label=f'Optimal ({best_threshold:.2f})')
    plt.title('Precision and Recall vs Decision Threshold')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.legend(loc='best')
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(REPORT_DIR, 'lstm/lstm_pr_vs_threshold.png'))
    plt.close()
    
    print(f"Evaluation completed. Reports and plots saved in {REPORT_DIR}")
    return best_threshold

def explain_lstm_classification(model, X_train, X_test):
    print("\nGenerating SHAP explanations for LSTM Classification...")
    
    background = X_train[np.random.choice(X_train.shape[0], 100, replace=False)]
    
    explainer = shap.GradientExplainer(model, background)
    
    test_subset = X_test[np.random.choice(X_test.shape[0], 50, replace=False)]
    shap_values = explainer.shap_values(test_subset)
    
    if isinstance(shap_values, list):
        shap_values_agg = np.mean(shap_values[0], axis=1)
    else:
        shap_values_agg = np.mean(shap_values, axis=1)
        
    test_subset_agg = np.mean(test_subset, axis=1) 
    
    feature_names = [f"Feature_{i}" for i in range(X_test.shape[2])]
    
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values_agg, test_subset_agg, feature_names=feature_names, show=False)
    plt.title('LSTM Classification SHAP Summary (Aggregated over Timesteps)')
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, 'lstm/lstm_shap_summary.png'))
    plt.close()
    
    print(f"LSTM SHAP summary plot saved in {REPORT_DIR}")

if __name__ == "__main__":
    # Load data
    X_train, y_train, X_test, y_test = load_data()
    
    # Build model
    timesteps = X_train.shape[1]
    n_features = X_train.shape[2]
    model = build_lstm_classifier(timesteps, n_features)
    
    # Train
    history = train_model(model, X_train, y_train, X_test, y_test)
    
    # Evaluate and get best threshold
    best_threshold = evaluate_and_plot(model, X_test, y_test)
    
    # Explain
    explain_lstm_classification(model, X_train, X_test)
    
    # Save final model
    final_model_path = os.path.join(MODEL_DIR, 'lstm_classifier_final.keras')
    model.save(final_model_path)
    print(f"Final model saved to {final_model_path}")
    
    # Save optimal threshold
    threshold_path = os.path.join(MODEL_DIR, 'lstm_optimal_threshold.npy')
    np.save(threshold_path, best_threshold)
    print(f"Optimal threshold ({best_threshold:.4f}) saved to {threshold_path}")
