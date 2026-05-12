import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, RepeatVector, TimeDistributed, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from sklearn.metrics import precision_recall_curve, auc, classification_report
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
os.makedirs(os.path.join(REPORT_DIR, 'autoencoder'), exist_ok=True)

def load_data():
    print("Loading data...")
    X_train = np.load(os.path.join(DATA_DIR, 'X_seq_train.npy'))
    y_train = np.load(os.path.join(DATA_DIR, 'y_anom_train.npy'))
    X_test = np.load(os.path.join(DATA_DIR, 'X_seq_test.npy'))
    y_test = np.load(os.path.join(DATA_DIR, 'y_anom_test.npy'))
    
    X_train_normal = X_train[y_train == 0]
    
    print(f"X_train_normal shape: {X_train_normal.shape}")
    print(f"X_test shape: {X_test.shape}")
    
    return X_train_normal, X_test, y_test

def build_improved_model(timesteps, n_features):
    print("Building LSTM Autoencoder")
    model = Sequential([
        # Encoder
        LSTM(64, activation='tanh', input_shape=(timesteps, n_features), 
             return_sequences=True, kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Dropout(0.2),
        LSTM(16, activation='tanh', return_sequences=False),
        
        # Bottleneck
        RepeatVector(timesteps),
        
        # Decoder
        LSTM(16, activation='tanh', return_sequences=True),
        Dropout(0.2),
        LSTM(64, activation='tanh', return_sequences=True),
        BatchNormalization(),
        
        # Output Layer
        TimeDistributed(Dense(n_features))
    ])
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss='mse') 
    model.summary()
    return model

def train_model(model, X_train):
    print("Starting training...")
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-5,
        verbose=1
    )
    
    history = model.fit(
        X_train, X_train,
        epochs=200,
        batch_size=16,
        validation_split=0.15,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )
    return history

def calculate_threshold(model, X_train):
    print("Calculating reconstruction error threshold...")
    X_train_pred = model.predict(X_train)
    train_mse_loss = np.mean(np.square(X_train_pred - X_train), axis=(1, 2))
    
    threshold_p95 = np.percentile(train_mse_loss, 95)
    threshold_p99 = np.percentile(train_mse_loss, 99)
    threshold_std = np.mean(train_mse_loss) + 3 * np.std(train_mse_loss)
    
    threshold = threshold_p95
    print(f"Threshold (95th percentile): {threshold:.6f}")
    print(f"Threshold (99th percentile): {threshold_p99:.6f}")
    print(f"Threshold (Mean + 3*Std): {threshold_std:.6f}")
    
    return threshold, train_mse_loss

def evaluate_model(model, X_test, y_test, threshold):
    print("Evaluating on test set...")
    X_test_pred = model.predict(X_test)
    test_mse_loss = np.mean(np.square(X_test_pred - X_test), axis=(1, 2))
    
    # Predict anomalies
    y_pred = (test_mse_loss > threshold).astype(int)
    
    # Classification Report
    print("\nClassification Report (using 95th percentile threshold):")
    print(classification_report(y_test, y_pred))
    
    # Plot Error Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(test_mse_loss, bins=50, kde=True, color='blue', label='Reconstruction Error')
    plt.axvline(threshold, color='red', linestyle='--', label=f'Threshold ({threshold:.4f})')
    plt.title('Reconstruction Error Distribution (Test Set - MSE)')
    plt.xlabel('MSE Loss')
    plt.ylabel('Frequency')
    plt.legend()
    plt.savefig(os.path.join(REPORT_DIR, 'autoencoder/ae_error_distribution.png'))
    plt.close()
    
    # Precision-Recall Curve
    precision, recall, thresholds_pr = precision_recall_curve(y_test, test_mse_loss)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(10, 6))
    plt.plot(recall, precision, label=f'AUC = {pr_auc:.4f}')
    plt.title('Precision-Recall Curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(REPORT_DIR, 'autoencoder/ae_precision_recall_curve.png'))
    plt.close() 
    
    print(f"plots saved as in {REPORT_DIR}/autoencoder/")
    return test_mse_loss

def explain_autoencoder(model, X_test):
    print("\nSHAP explanations")
    
    background = X_test[np.random.choice(X_test.shape[0], 100, replace=False)]
    
    def predict_mse(data):
        data_reshaped = data.reshape(-1, 12, 7)
        preds = model.predict(data_reshaped, verbose=0)
        mse = np.mean(np.square(preds - data_reshaped), axis=(1, 2))
        return mse.reshape(-1, 1)

    explainer = shap.KernelExplainer(predict_mse, background.reshape(background.shape[0], -1))
    test_subset = X_test[np.random.choice(X_test.shape[0], 5, replace=False)]
    shap_values = explainer.shap_values(test_subset.reshape(test_subset.shape[0], -1))
    
    feature_names = ['age', 'sex', 'bmi', 'children', 'smoker', 'region', 'charges']
    
    if isinstance(shap_values, list):
        shap_data = np.array(shap_values[0]) if len(shap_values[0].shape) > 1 else np.array(shap_values)
    else:
        shap_data = shap_values
    shap_reshaped = shap_data.reshape(test_subset.shape[0], 12, 7)
    shap_agg = np.mean(shap_reshaped, axis=1) 
    
    test_subset_agg = np.mean(test_subset, axis=1)
    
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_agg, test_subset_agg, feature_names=feature_names, show=False)
    plt.title('Autoencoder SHAP Summary')
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, 'autoencoder/autoencoder_shap_summary.png'))
    plt.close()
    print(f"Autoencoder SHAP summary saved in {REPORT_DIR}/autoencoder/")

if __name__ == "__main__":
    # Load data
    X_train_normal, X_test, y_test = load_data()
    
    # Build model
    timesteps = X_train_normal.shape[1]
    n_features = X_train_normal.shape[2]
    model = build_improved_model(timesteps, n_features)
    
    # Train
    history = train_model(model, X_train_normal)
    
    # Threshold
    threshold, train_mse_loss = calculate_threshold(model, X_train_normal)
    
    # Evaluate
    test_mae_loss = evaluate_model(model, X_test, y_test, threshold)
    
    # SHAP
    explain_autoencoder(model, X_test)
    
    # Save model
    model_path = os.path.join(MODEL_DIR, 'autoencoder_fraud.keras')
    model.save(model_path)
    print(f"Model saved to {model_path}")
    
    # Save threshold
    np.save(os.path.join(MODEL_DIR, 'ae_threshold.npy'), threshold)
    print("Threshold saved.")
