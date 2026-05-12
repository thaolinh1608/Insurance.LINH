import numpy as np
import pandas as pd
import os
import joblib
import tensorflow as tf
from catboost import CatBoostClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, precision_recall_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

# Paths
DATA_DIR = 'data/processed'
MODEL_DIR = 'models'
REPORT_DIR = 'reports'
SCALER_DIR = os.path.join(MODEL_DIR, 'scalers')

os.makedirs(os.path.join(REPORT_DIR, 'ensemble'), exist_ok=True)

def load_ensemble_assets():
    print("Loading models and thresholds...")
    assets = {}
    
    # CatBoost
    assets['cat_model'] = CatBoostClassifier()
    assets['cat_model'].load_model(os.path.join(MODEL_DIR, 'catboost_risk_v1.cbm'))
    
    # LSTM Classification
    assets['lstm_model'] = tf.keras.models.load_model(os.path.join(MODEL_DIR, 'lstm_classifier_final.keras'))
    
    # Autoencoder
    assets['ae_model'] = tf.keras.models.load_model(os.path.join(MODEL_DIR, 'autoencoder_fraud.keras'))
    assets['ae_threshold'] = np.load(os.path.join(MODEL_DIR, 'ae_threshold.npy'))
    
    # Encoders & Scalers
    assets['le_sex'] = joblib.load(os.path.join(SCALER_DIR, 'le_sex.pkl'))
    assets['le_smoker'] = joblib.load(os.path.join(SCALER_DIR, 'le_smoker.pkl'))
    assets['le_region'] = joblib.load(os.path.join(SCALER_DIR, 'le_region.pkl'))
    assets['scaler'] = joblib.load(os.path.join(SCALER_DIR, 'minmax_scaler.pkl'))
    
    return assets

def load_test_data():
    print("Loading test data...")
    X_cat_test = pd.read_csv(os.path.join(DATA_DIR, 'X_cat_test.csv'))
    X_seq_test = np.load(os.path.join(DATA_DIR, 'X_seq_test.npy'))
    y_anom = np.load(os.path.join(DATA_DIR, 'y_anom_test.npy'))
    y_spike = np.load(os.path.join(DATA_DIR, 'y_spike_test.npy'))
    y_combined = np.load(os.path.join(DATA_DIR, 'y_combined_test.npy'))
    return X_cat_test, X_seq_test, y_combined, y_anom, y_spike

def run_ensemble_bulk(assets, X_cat, X_seq):
    print("Running ensemble inference...")
    p_cat = assets['cat_model'].predict_proba(X_cat)[:, 1]
    p_lstm = assets['lstm_model'].predict(X_seq, verbose=0).ravel()
    
    seq_pred = assets['ae_model'].predict(X_seq, verbose=0)
    ae_mse = np.mean(np.square(seq_pred - X_seq), axis=(1, 2))
    p_ae = 1 / (1 + np.exp(-5 * (ae_mse / assets['ae_threshold'] - 1)))
    
    final_score = (0.4 * p_cat) + (0.4 * p_lstm) + (0.2 * p_ae)
    return final_score, p_cat, p_lstm, p_ae

def evaluate_and_compare(y_true, final_score, p_cat, p_lstm, p_ae):
    auc_ens = roc_auc_score(y_true, final_score)
    auc_cat = roc_auc_score(y_true, p_cat)
    auc_lstm = roc_auc_score(y_true, p_lstm)
    auc_ae = roc_auc_score(y_true, p_ae)
    
    print("\n" + "="*50)
    print("FINAL ENSEMBLE EVALUATION (Combined Fraud Target)")
    print("="*50)
    print(f"CatBoost AUC:    {auc_cat:.4f}")
    print(f"LSTM AUC:        {auc_lstm:.4f}")
    print(f"Autoencoder AUC: {auc_ae:.4f}")
    print(f"--- ENSEMBLE AUC: {auc_ens:.4f} ---")
    
    # Threshold optimization
    precision, recall, thresholds = precision_recall_curve(y_true, final_score)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    
    print(f"\nOptimal Ensemble Threshold: {best_threshold:.4f} (F1={best_f1:.4f})")
    
    y_pred = (final_score >= best_threshold).astype(int)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))
    
    # Visualizations
    plt.figure(figsize=(10, 6))
    models = ['CatBoost', 'LSTM', 'Autoencoder', 'Ensemble']
    aucs = [auc_cat, auc_lstm, auc_ae, auc_ens]
    sns.barplot(x=models, y=aucs, hue=models, palette='viridis', legend=False)
    plt.title('Comparison of Model Performance (AUC)')
    plt.ylim(0.5, 1.0)
    plt.ylabel('ROC AUC')
    plt.savefig(os.path.join(REPORT_DIR, 'ensemble/ensemble_model_comparison.png'))
    plt.close()
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Ensemble Confusion Matrix (T={best_threshold:.2f})')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(os.path.join(REPORT_DIR, 'ensemble/ensemble_confusion_matrix.png'))
    plt.close()

def get_input_with_hint(prompt, valid_options=None, range_hint=None):
    full_prompt = f"{prompt}"
    if valid_options:
        full_prompt += f" [{'/'.join(valid_options)}]"
    if range_hint:
        full_prompt += f" ({range_hint})"
    full_prompt += ": "
    
    while True:
        val = input(full_prompt).strip().lower()
        if valid_options and val not in valid_options:
            print(f"Invalid input. Please choose from: {', '.join(valid_options)}")
            continue
        return val

def run_interactive_prediction(assets):
    print("\n" + "="*50)
    print("INTERACTIVE FRAUD PREDICTION MODE")
    print("="*50)
    print("Note: Enter realistic values to see how the AI Brain reacts.")
    
    try:
        age = float(input("Age [Typical: 18-64]: "))
        sex = get_input_with_hint("Sex", valid_options=['female', 'male'])
        bmi = float(input("BMI [Normal: 18-30 | Obese: >30]: "))
        children = int(input("Number of Children [0-5]: "))
        smoker = get_input_with_hint("Smoker", valid_options=['yes', 'no'])
        region = get_input_with_hint("Region", valid_options=['northeast', 'northwest', 'southeast', 'southwest'])
        
        print("\n-- Insurance Charges History (12 Months) ---")
        print("Reference: Normal [1,000 - 15,000] | Suspicious Spike [> 30,000]")
        charges_history = []
        for i in range(1, 13):
            while True:
                try:
                    val = float(input(f"  Month {i:02d} charges ($): "))
                    charges_history.append(val)
                    break
                except ValueError:
                    print("Please enter a valid number for charges.")
            
        sex_enc = assets['le_sex'].transform([sex])[0]
        smoker_enc = assets['le_smoker'].transform([smoker])[0]
        region_enc = assets['le_region'].transform([region])[0]
        
        # Scale for the 12th month
        last_month_charges = charges_history[-1]
        cols_to_scale = ['age', 'bmi', 'charges']
        scaled_nums = assets['scaler'].transform(pd.DataFrame([[age, bmi, last_month_charges]], columns=cols_to_scale))[0]
        
        X_cat = pd.DataFrame([{
            'age': scaled_nums[0], 'sex': sex_enc, 'bmi': scaled_nums[1],
            'children': children, 'smoker': smoker_enc, 'region': region_enc,
            'charges': scaled_nums[2]
        }])
        
        # Build sequence
        X_seq = []
        for c in charges_history:
            sc = assets['scaler'].transform(pd.DataFrame([[age, bmi, c]], columns=cols_to_scale))[0]
            X_seq.append([sc[0], sex_enc, sc[1], children, smoker_enc, region_enc, sc[2]])
        X_seq = np.array([X_seq])

        print("\n" + "..."*10 + "ANALYZING " + "..."*10)
        
        # CatBoost 
        p_cat = assets['cat_model'].predict_proba(X_cat)[0, 1]
        
        # LSTM 
        p_lstm = assets['lstm_model'].predict(X_seq, verbose=0)[0][0]
        
        # Autoencoder  
        seq_pred = assets['ae_model'].predict(X_seq, verbose=0)
        ae_mse = np.mean(np.square(seq_pred - X_seq))
        p_ae = 1 / (1 + np.exp(-5 * (ae_mse / assets['ae_threshold'] - 1)))
        
        # Combined 
        final_score = (0.4 * p_cat) + (0.4 * p_lstm) + (0.2 * p_ae)
        
        print("\n" + "="*48)
        print(f"FINAL FRAUD RISK SCORE: {final_score:7.2%}            ")
        status = "HIGH RISK (SUSPICIOUS)" if final_score > 0.4 else "LOW RISK"
        print(f"VERDICT: {status:37s} ")
        print("="*48)
        print(f"CatBoost (Static):      {p_cat:8.4f}    ")
        print(f"LSTM (Sequential):      {p_lstm:8.4f}    ")
        print(f"Autoencoder (Anomaly):  {p_ae:8.4f}    ")
        print("="*48)
        
    except Exception as e:
        print(f"\n Error: {e}")
        print(" Enter valid values and try again.")

if __name__ == "__main__":
    assets = load_ensemble_assets()
    
    print("\nSELECT MODE:")
    print("1. Evaluation(Run on Test Data)")
    print("2. Prediction (Manual Input)")
    choice = input("Choice (1 or 2): ")
    
    if choice == '1':
        X_cat, X_seq, y_combined, y_anom, y_spike = load_test_data()
        final_score, p_cat, p_lstm, p_ae = run_ensemble_bulk(assets, X_cat, X_seq)
        evaluate_and_compare(y_combined, final_score, p_cat, p_lstm, p_ae)
        
        # Save results 
        results_df = X_cat.copy()
        results_df['target_combined'] = y_combined
        results_df['ensemble_score'] = final_score
        
        temp_df = results_df[['age', 'bmi', 'charges']].copy()
        results_df[['age', 'bmi', 'charges']] = assets['scaler'].inverse_transform(temp_df)
        results_df['sex'] = assets['le_sex'].inverse_transform(results_df['sex'].astype(int))
        results_df['smoker'] = assets['le_smoker'].inverse_transform(results_df['smoker'].astype(int))
        results_df['region'] = assets['le_region'].inverse_transform(results_df['region'].astype(int))
        
        results_path = os.path.join(REPORT_DIR, 'ensemble/final_ensemble_results.csv')
        results_df.to_csv(results_path, index=False)
        print(f"\nresults saved to {results_path}")
        
    elif choice == '2':
        run_interactive_prediction(assets)
    else:
        print("Invalid choice.")
