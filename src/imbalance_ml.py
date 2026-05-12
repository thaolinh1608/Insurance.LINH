import pandas as pd
import numpy as np
import os
from imblearn.over_sampling import SMOTE
from collections import Counter

processed_dir = 'data/processed/'
X_cat_test_path = os.path.join(processed_dir, 'X_cat_test.csv')

X_cat_train = pd.read_csv(os.path.join(processed_dir, 'X_cat_train.csv'))
y_spike_train = np.load(os.path.join(processed_dir, 'y_spike_train.npy'))
y_anom_train = np.load(os.path.join(processed_dir, 'y_anom_train.npy'))

y_combined_train = np.logical_or(y_spike_train, y_anom_train).astype(int)

print("--- Before handling imbalance (Combined Target) ---")
print(f"Sample count X_cat_train: {X_cat_train.shape}")
print(f"Label distribution y_combined: {Counter(y_combined_train)}")

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_cat_train, y_combined_train)

print("\n--- After handling imbalance (SMOTE) ---")
print(f"New sample count: {X_resampled.shape}")
print(f"New label distribution: {Counter(y_resampled)}")

X_resampled.to_csv(os.path.join(processed_dir, 'X_cat_train_combined_smote.csv'), index=False)
np.save(os.path.join(processed_dir, 'y_combined_train_smote.npy'), y_resampled)

y_spike_test = np.load(os.path.join(processed_dir, 'y_spike_test.npy'))
y_anom_test = np.load(os.path.join(processed_dir, 'y_anom_test.npy'))
y_combined_test = np.logical_or(y_spike_test, y_anom_test).astype(int)
np.save(os.path.join(processed_dir, 'y_combined_test.npy'), y_combined_test)

print(f"\nSaved combined resampled data to '{processed_dir}'.")
