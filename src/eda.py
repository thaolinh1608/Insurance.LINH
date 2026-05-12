import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

# Config
DATA_PATH = 'data/raw/insurance_timeseries.csv'
REPORT_DIR = 'reports/eda'
os.makedirs(REPORT_DIR, exist_ok=True)

# Set style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.family'] = 'DejaVu Sans'

def run_advanced_eda():
    print("--- Starting Data Analysis ---")
    
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found!")
        return
        
    df = pd.read_csv(DATA_PATH)
    
    # Class Distribution 
    plt.figure(figsize=(8, 6))
    counts = df['Is_Anomaly'].value_counts()
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="viridis", legend=False)
    plt.title('Distribution of Anomaly (Fraud) Labels')
    plt.xlabel('Is Anomaly (0: No, 1: Yes)')
    plt.ylabel('Count')
    plt.savefig(os.path.join(REPORT_DIR, '01_class_distribution.png'))
    plt.close()
    
    # Correlation Heatmap
    df_encoded = df.copy()
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    for col in ['sex', 'smoker', 'region']:
        df_encoded[col] = le.fit_transform(df_encoded[col])
        
    plt.figure(figsize=(10, 8))
    corr = df_encoded.drop(columns=['Customer_ID', 'Month']).corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', square=True, linewidths=.5)
    plt.title('Feature Correlation Matrix')
    plt.savefig(os.path.join(REPORT_DIR, '02_correlation_heatmap.png'))
    plt.close()
    
    # Charges by Smoker
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='smoker', y='charges', hue='smoker', palette="Set2")
    plt.title('Insurance Charges: Smoker vs Non-Smoker')
    plt.savefig(os.path.join(REPORT_DIR, '03_charges_by_smoker.png'))
    plt.close()
    
    # BMI vs Charges 
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='bmi', y='charges', hue='smoker', alpha=0.6)
    plt.title('Charges vs BMI (Segmented by Smoker)')
    plt.savefig(os.path.join(REPORT_DIR, '04_bmi_vs_charges.png'))
    plt.close()
    
    # Time-Series 
    anom_customers = df[df['Is_Anomaly'] == 1]['Customer_ID'].unique()[:5]
    if len(anom_customers) > 0:
        plt.figure(figsize=(12, 6))
        df_anom = df[df['Customer_ID'].isin(anom_customers)]
        sns.lineplot(data=df_anom, x='Month', y='charges', hue='Customer_ID', marker='o')
        plt.title('Spending Trends of Fraud-Labeled Customers (12 Months)')
        plt.xticks(range(1, 13))
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(REPORT_DIR, '05_fraud_trends_timeline.png'))
        plt.close()
        
    # Region-wise Charges
    plt.figure(figsize=(10, 6))
    sns.violinplot(data=df, x='region', y='charges', hue='region', palette="pastel", legend=False)
    plt.title('Charges Distribution by Region')
    plt.savefig(os.path.join(REPORT_DIR, '06_region_distribution.png'))
    plt.close()

    print(f"--- Completed! All {len(os.listdir(REPORT_DIR))} plots saved in {REPORT_DIR} ---")

if __name__ == "__main__":
    run_advanced_eda()
