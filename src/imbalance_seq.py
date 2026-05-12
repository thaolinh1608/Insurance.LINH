import numpy as np
import os
from imblearn.over_sampling import SMOTE
from collections import Counter

processed_dir = 'data/processed/'
X_seq_train = np.load(os.path.join(processed_dir, 'X_seq_train.npy'))
y_anom_train = np.load(os.path.join(processed_dir, 'y_anom_train.npy'))

print(f"Original shape: {X_seq_train.shape}")
print(f"Original distribution: {Counter(y_anom_train)}")

n_samples, n_months, n_features = X_seq_train.shape
X_flat = X_seq_train.reshape(n_samples, -1)

smote = SMOTE(random_state=42)
X_flat_resampled, y_anom_resampled = smote.fit_resample(X_flat, y_anom_train)

X_seq_resampled = X_flat_resampled.reshape(-1, n_months, n_features)

print(f"New shape: {X_seq_resampled.shape}")
print(f"New distribution: {Counter(y_anom_resampled)}")

os.makedirs(processed_dir, exist_ok=True)
np.save(os.path.join(processed_dir, 'X_seq_train_smote.npy'), X_seq_resampled)
np.save(os.path.join(processed_dir, 'y_anom_train_smote.npy'), y_anom_resampled)

print(f"\nSuccessfully oversampled sequence data.")
print(f"Saved X_seq_train_smote.npy and y_anom_train_smote.npy to {processed_dir}")