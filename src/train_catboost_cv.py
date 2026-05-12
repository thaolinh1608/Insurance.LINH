import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, recall_score, precision_score, roc_curve, auc, confusion_matrix, f1_score

# Paths
DATA_DIR = 'data/processed'
REPORT_DIR = 'reports'
os.makedirs(REPORT_DIR, exist_ok=True)

def load_combined_data():
    print("Loading and combining original dataset")
    
    # Load data
    X_train = pd.read_csv(os.path.join(DATA_DIR, 'X_cat_train.csv'))
    y_train = np.load(os.path.join(DATA_DIR, 'y_spike_train.npy'))
    
    X_test = pd.read_csv(os.path.join(DATA_DIR, 'X_cat_test.csv'))
    y_test = np.load(os.path.join(DATA_DIR, 'y_spike_test.npy'))
    
    # Combine to from the full original dataset for K-Fold
    X = pd.concat([X_train, X_test], axis=0).reset_index(drop=True)
    y = np.concatenate([y_train, y_test])

    
    print(f"Full dataset shape: {X.shape}")
    print(f"Class distribution: {np.bincount(y.astype(int))}")
    
    return X, y

def train_catboost_cv(X, y):
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    cat_features = ['sex', 'smoker', 'region']
    for col in cat_features:
        if col in X.columns:
            X[col] = X[col].astype(int)
    
    auc_scores = []
    recall_scores = []
    precision_scores = []
    
    feature_importances = np.zeros(X.shape[1])
    
    # To store out-of-fold predictions
    oof_probs = np.zeros(len(y))
    oof_y = np.zeros(len(y))
    
    plt.figure(figsize=(10, 8))
    
    print(f"\nStarting {n_splits}-Fold Stratified Cross-Validation...")
    
    for i, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Calculate scale_pos_weight
        num_pos = np.sum(y_train == 1)
        num_neg = np.sum(y_train == 0)
        spw = num_neg / num_pos if num_pos > 0 else 1
        
        model = CatBoostClassifier(
            iterations=1000,
            learning_rate=0.05,
            depth=6,
            loss_function='Logloss',
            eval_metric='AUC',
            random_seed=42,
            verbose=0, 
            scale_pos_weight=spw
        )
        
        model.fit(
            X_train, y_train,
            cat_features=cat_features,
            eval_set=(X_val, y_val),
            early_stopping_rounds=100,
            use_best_model=True
        )
        
        # Predictions
        y_prob = model.predict_proba(X_val)[:, 1]
        
        # Use user-defined threshold 0.2
        threshold = 0.2
        y_pred = (y_prob >= threshold).astype(int)
        
        # Store for OOF evaluation
        oof_probs[val_idx] = y_prob
        oof_y[val_idx] = y_val
        
        # Metrics
        fold_auc = roc_auc_score(y_val, y_prob)
        fold_recall = recall_score(y_val, y_pred)
        fold_precision = precision_score(y_val, y_pred, zero_division=0)
        
        auc_scores.append(fold_auc)
        recall_scores.append(fold_recall)
        precision_scores.append(fold_precision)
        
        # Feature Importance
        feature_importances += model.get_feature_importance()
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_val, y_prob)
        plt.plot(fpr, tpr, lw=1, alpha=0.6, label=f'Fold {i+1} (AUC = {fold_auc:.3f})')
        
        print(f"Fold {i+1}: AUC={fold_auc:.4f}, Recall={fold_recall:.4f}, Precision={fold_precision:.4f}")

    # Aggregate Results
    mean_auc = np.mean(auc_scores)
    std_auc = np.std(auc_scores)
    mean_recall = np.mean(recall_scores)
    std_recall = np.std(recall_scores)
    
    print("\n" + "="*30)
    print(f"Overall Results ({n_splits} Folds) - Threshold 0.2:")
    print(f"AUC:    {mean_auc:.4f} (+/- {std_auc:.4f})")
    print(f"Recall: {mean_recall:.4f} (+/- {std_recall:.4f})")
    print("="*30)
    
    # Finalize ROC Plot
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', alpha=0.8)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'CatBoost CV ROC Curves (Mean AUC = {mean_auc:.3f})')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(REPORT_DIR, 'catboost_cv_roc_curves.png'))
    plt.close()
    
    # Plot Mean Feature Importance
    avg_importance = feature_importances / n_splits
    fi_df = pd.DataFrame({'Feature': X.columns, 'Importance': avg_importance}).sort_values(by='Importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=fi_df, hue='Feature', palette='viridis', legend=False)
    plt.title('Average Feature Importance across 5 Folds')
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, 'catboost_cv_feature_importance.png'))
    plt.close()
    
    print(f"CV reports and plots saved in {REPORT_DIR}")

    # Aggregated Confusion Matrix (at threshold 0.2)
    oof_preds = (oof_probs >= 0.2).astype(int)
    cm = confusion_matrix(oof_y, oof_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Aggregated Confusion Matrix (Threshold = 0.2)')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.savefig(os.path.join(REPORT_DIR, 'catboost_cv_confusion_matrix.png'))
    plt.close()

    find_optimal_threshold_cv(oof_y, oof_probs)

def find_optimal_threshold_cv(y_true, y_probs):
    print("\nFinding optimal threshold on Out-of-Fold predictions")
    thresholds = np.arange(0.1, 0.95, 0.05)
    precisions = []
    recalls = []
    f1s = []
    
    for t in thresholds:
        y_pred = (y_probs >= t).astype(int)
        precisions.append(precision_score(y_true, y_pred, zero_division=0))
        recalls.append(recall_score(y_true, y_pred, zero_division=0))
        f1s.append(f1_score(y_true, y_pred, zero_division=0))
        
    results = pd.DataFrame({
        'threshold': thresholds,
        'precision': precisions,
        'recall': recalls,
        'f1_score': f1s
    })
    
    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, precisions, label='Precision', marker='o', color='blue')
    plt.plot(thresholds, recalls, label='Recall', marker='s', color='green')
    plt.plot(thresholds, f1s, label='F1-score', marker='d', linestyle='--', color='red')
    plt.axhline(y=0.75, color='orange', linestyle=':', label='Recall Target (75%)')
    
    plt.title('CatBoost CV: Precision-Recall Trade-off')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(REPORT_DIR, 'catboost_cv_threshold_tuning.png'))
    plt.close()
    
    # Suggest threshold
    eligible = results[results['recall'] >= 0.75]
    print("-" * 30)
    if not eligible.empty:
        # Pick threshold with highest Precision among those with Recall >= 75%
        best_row = eligible.sort_values(by='precision', ascending=False).iloc[0]
        print(f"Suggested Threshold: {best_row['threshold']:.2f}")
        print(f"Recall: {best_row['recall']:.4f}")
        print(f"Precision: {best_row['precision']:.4f}")
        print(f"F1-score: {best_row['f1_score']:.4f}")
    else:
        print("No threshold found with Recall >= 75%.")
        best_recall_row = results.sort_values(by='recall', ascending=False).iloc[0]
        print(f"Best available Recall Threshold: {best_recall_row['threshold']:.2f} (Recall: {best_recall_row['recall']:.4f})")
    print("-" * 30)

if __name__ == "__main__":
    X, y = load_combined_data()
    train_catboost_cv(X, y)
