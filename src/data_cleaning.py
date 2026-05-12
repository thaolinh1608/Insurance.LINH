import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Create necessary directories
os.makedirs('reports/figures', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

file_path = 'data/raw/insurance_timeseries.csv'
df = pd.read_csv(file_path)
total_rows = len(df)

print(f"--- Initial Data Overview ---")
print(f"Total rows: {total_rows}")

def detect_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers_mask = (data[column] < lower_bound) | (data[column] > upper_bound)
    return outliers_mask, lower_bound, upper_bound

bmi_outliers_mask, _, _ = detect_outliers_iqr(df, 'bmi')
charges_outliers_mask, _, _ = detect_outliers_iqr(df, 'charges')

combined_outliers_mask = bmi_outliers_mask | charges_outliers_mask
df_outliers = df[combined_outliers_mask]

n_outliers = len(df_outliers)
print(f"\nNumber of Outliers detected (IQR): {n_outliers}")
print(f"Outlier percentage: {(n_outliers / total_rows) * 100:.2f}%")
anomalous_outliers = df_outliers[df_outliers['Is_Anomaly'] == 1]
n_anomalous_outliers = len(anomalous_outliers)
print(f"Outliers with Is_Anomaly = 1 (to be kept): {n_anomalous_outliers}")
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
sns.boxplot(y=df['bmi'], color='skyblue')
plt.title('Boxplot BMI (Trước lọc)')

plt.subplot(1, 3, 2)
sns.boxplot(y=df['charges'], color='salmon')
plt.title('Boxplot Charges (Trước lọc)')

plt.subplot(1, 3, 3)
sns.scatterplot(data=df, x='age', y='charges', hue='Is_Anomaly', alpha=0.6)
plt.title('Scatter Age vs Charges')

plt.tight_layout()
plt.savefig('reports/figures/outliers_before_cleaning.png')
print("\nSaved BEFORE cleaning plots to reports/figures/outliers_before_cleaning.png")

df_clean = df[~combined_outliers_mask | (df['Is_Anomaly'] == 1)].copy()

print(f"\n--- After Data Cleaning ---")
print(f"Remaining rows: {len(df_clean)}")
print(f"Rows removed: {total_rows - len(df_clean)}")

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.boxplot(y=df_clean['bmi'], color='lightgreen')
plt.title('Boxplot BMI (Sau lọc)')

plt.subplot(1, 2, 2)
sns.boxplot(y=df_clean['charges'], color='gold')
plt.title('Boxplot Charges (Sau lọc)')

plt.tight_layout()
plt.savefig('reports/figures/outliers_after_cleaning.png')
print("Saved AFTER cleaning plots to reports/figures/outliers_after_cleaning.png")
os.makedirs('data/processed', exist_ok=True)
df_clean.to_csv('data/processed/insurance_timeseries_cleaned.csv', index=False)
print("Saved cleaned data to: data/processed/insurance_timeseries_cleaned.csv")

plt.show()
