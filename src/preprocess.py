import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib
import os

#Load data
file_path = 'data/processed/insurance_timeseries_cleaned.csv'
df = pd.read_csv(file_path)

print(f"Loaded data with shape: {df.shape}")

le_sex = LabelEncoder()
le_smoker = LabelEncoder()
le_region = LabelEncoder()

df['sex'] = le_sex.fit_transform(df['sex'])
df['smoker'] = le_smoker.fit_transform(df['smoker'])
df['region'] = le_region.fit_transform(df['region'])

scaler = MinMaxScaler()
cols_to_scale = ['age', 'bmi', 'charges']
df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

os.makedirs('models/scalers', exist_ok=True)
joblib.dump(scaler, 'models/scalers/minmax_scaler.pkl')
joblib.dump(le_sex, 'models/scalers/le_sex.pkl')
joblib.dump(le_smoker, 'models/scalers/le_smoker.pkl')
joblib.dump(le_region, 'models/scalers/le_region.pkl')

print("Encoding and Scaling completed. Scalers saved in 'models/scalers/'.")

#Split data
counts = df.groupby('Customer_ID').size()
valid_customers = counts[counts == 12].index
df = df[df['Customer_ID'].isin(valid_customers)].reset_index(drop=True)

unique_customers = df['Customer_ID'].unique()
train_ids, test_ids = train_test_split(unique_customers, test_size=0.2, random_state=42)

train_df = df[df['Customer_ID'].isin(train_ids)].reset_index(drop=True)
test_df = df[df['Customer_ID'].isin(test_ids)].reset_index(drop=True)

print(f"Split data: {len(train_ids)} train customers, {len(test_ids)} test customers (all with 12 months).")


def prepare_catboost_data(data):
    static_data = data[data['Month'] == 12].copy()
    features = static_data.drop(columns=['Customer_ID', 'Month', 'Is_Anomaly', 'Is_Spike'])
    labels_spike = static_data['Is_Spike']
    labels_anomaly = static_data['Is_Anomaly']
    return features, labels_spike, labels_anomaly

X_cat_train, y_spike_cat_train, y_anom_cat_train = prepare_catboost_data(train_df)
X_cat_test, y_spike_cat_test, y_anom_cat_test = prepare_catboost_data(test_df)

print(f"CatBoost data shape: {X_cat_train.shape}")


def prepare_sequence_data(data):
    feature_cols = ['age', 'sex', 'bmi', 'children', 'smoker', 'region', 'charges']
    
    customers = data['Customer_ID'].unique()
    n_customers = len(customers)
    n_months = 12
    n_features = len(feature_cols)
    
    X_3d = np.zeros((n_customers, n_months, n_features))
    y_spike = np.zeros(n_customers)
    y_anomaly = np.zeros(n_customers)
    
    for i, cust_id in enumerate(customers):
        cust_data = data[data['Customer_ID'] == cust_id].sort_values('Month')
        
        X_3d[i] = cust_data[feature_cols].values
        
        y_spike[i] = cust_data['Is_Spike'].iloc[-1]
        y_anomaly[i] = cust_data['Is_Anomaly'].iloc[-1]
        
    return X_3d, y_spike, y_anomaly

X_seq_train, y_spike_seq_train, y_anom_seq_train = prepare_sequence_data(train_df)
X_seq_test, y_spike_seq_test, y_anom_seq_test = prepare_sequence_data(test_df)

print(f"Sequence data shape: {X_seq_train.shape}")

# save result
os.makedirs('data/processed', exist_ok=True)

X_cat_train.to_csv('data/processed/X_cat_train.csv', index=False)
X_cat_test.to_csv('data/processed/X_cat_test.csv', index=False)

np.save('data/processed/X_seq_train.npy', X_seq_train)
np.save('data/processed/X_seq_test.npy', X_seq_test)
np.save('data/processed/y_spike_train.npy', y_spike_seq_train)
np.save('data/processed/y_anom_train.npy', y_anom_seq_train)
np.save('data/processed/y_spike_test.npy', y_spike_seq_test)
np.save('data/processed/y_anom_test.npy', y_anom_seq_test)

print("Preprocessed data saved in 'data/processed/'.")
print("Done!")