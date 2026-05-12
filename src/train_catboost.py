import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_score, recall_score, f1_score
import shap

# Paths
DATA_DIR = 'data/processed'
MODEL_DIR = 'models'
REPORT_DIR = 'reports'

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(os.path.join(REPORT_DIR, 'catboost'), exist_ok=True)

def load_data():
    print("Loading CatBoost data...")
    X_train = pd.read_csv(os.path.join(DATA_DIR, 'X_cat_train_combined_smote.csv'))
    y_train = np.load(os.path.join(DATA_DIR, 'y_combined_train_smote.npy'))
    
    X_test = pd.read_csv(os.path.join(DATA_DIR, 'X_cat_test.csv'))
    y_test = np.load(os.path.join(DATA_DIR, 'y_combined_test.npy'))
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    return X_train, y_train, X_test, y_test

def train_catboost(X_train, y_train, X_test, y_test):
    print("Training CatBoostClassifier...")
    cat_features = ['sex', 'smoker', 'region'] 
    
    model = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        loss_function='Logloss',
        eval_metric='AUC',
        random_seed=42,
        verbose=100
    )
    
    model.fit(
        X_train, y_train,
        cat_features=cat_features,
        eval_set=(X_test, y_test),
        early_stopping_rounds=100,
        use_best_model=True,
    )
    return model

def evaluate_catboost(model, X_test, y_test):
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # ROC AUC
    auc_score = roc_auc_score(y_test, y_prob)
    print(f"ROC AUC Score: {auc_score:.4f}")
    
    # Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Confusion Matrix - CatBoost Risk Model')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.savefig(os.path.join(REPORT_DIR, 'catboost/catboost_confusion_matrix.png'))
    plt.close()
    
    # Feature Importance Plot
    importance = model.get_feature_importance()
    feature_names = X_test.columns
    fi_df = pd.DataFrame({'Feature': feature_names, 'Importance': importance}).sort_values(by='Importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=fi_df, hue='Feature', palette='viridis', legend=False)
    plt.title('Feature Importance - CatBoost Risk Model')
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, 'catboost/catboost_feature_importance.png'))
    plt.close()
    
    # ROC Curve Plot
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC AUC = {auc_score:.4f}', color='darkorange', lw=2)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - CatBoost Risk Model')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(REPORT_DIR, 'catboost/catboost_roc_curve.png'))
    plt.close()
    
    print(f"Evaluation reports and plots saved in {REPORT_DIR}")

def find_optimal_threshold(model, X_test, y_test):
    print("\nFinding optimal threshold...")
    y_prob = model.predict_proba(X_test)[:, 1]
    
    thresholds = np.arange(0.1, 0.95, 0.05)
    precisions = []
    recalls = []
    f1s = []
    
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        precisions.append(precision_score(y_test, y_pred, zero_division=0))
        recalls.append(recall_score(y_test, y_pred, zero_division=0))
        f1s.append(f1_score(y_test, y_pred, zero_division=0))
        
    # Results DataFrame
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
    
    plt.title('CatBoost: Precision-Recall Trade-off by Threshold')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(REPORT_DIR, 'catboost/catboost_threshold_tuning.png'))
    plt.close()
    
    eligible = results[results['recall'] >= 0.75]
    print("-" * 30)
    if not eligible.empty:
        best_row = eligible.sort_values(by='precision', ascending=False).iloc[0]
        print(f"Suggested Threshold: {best_row['threshold']:.2f}")
        print(f"Recall: {best_row['recall']:.4f}")
        print(f"Precision: {best_row['precision']:.4f}")
        print(f"F1-score: {best_row['f1_score']:.4f}")
    else:
        print("No threshold found with Recall >= 75%.")
        # Find threshold with highest Recall
        best_recall_row = results.sort_values(by='recall', ascending=False).iloc[0]
        print(f"Best available Recall Threshold: {best_recall_row['threshold']:.2f} (Recall: {best_recall_row['recall']:.4f})")
    print("-" * 30)
    
    return results

def explain_model_with_shap(model, X_test):
    print("\nGenerating SHAP explanations...")
    # TreeExplainer is perfect for CatBoost
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # Summary Plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, 'catboost/catboost_shap_summary.png'))
    plt.close()
    
    # Dependence Plot for 'smoker'
    plt.figure(figsize=(10, 6))
    shap.dependence_plot("smoker", shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, 'catboost/catboost_shap_dependence_smoker.png'))
    plt.close()
    print(f"SHAP plots saved in {REPORT_DIR}/catboost/")

if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_data()
    model = train_catboost(X_train, y_train, X_test, y_test)
    evaluate_catboost(model, X_test, y_test)
    find_optimal_threshold(model, X_test, y_test)
    explain_model_with_shap(model, X_test)
    
    # Save model
    model_path = os.path.join(MODEL_DIR, 'catboost_risk_v1.cbm')
    model.save_model(model_path)
    print(f"CatBoost model saved to {model_path}")
