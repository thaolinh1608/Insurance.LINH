import pandas as pd
import numpy as np
import os

def generate_timeseries_insurance(input_path, output_path):
    df = pd.read_csv(input_path)
    num_customers = len(df)
    
    df['Customer_ID'] = range(1, num_customers + 1)
    
    ts_data = []
    
    fluctuation_limit = 0.05
    risk_spike_rate = 0.10  
    anomaly_rate = 0.10 
    customers = df['Customer_ID'].unique()
    np.random.seed(42)
    anomaly_ids = np.random.choice(customers, size=int(num_customers * anomaly_rate), replace=False)
    
    remaining_customers = [c for c in customers if c not in anomaly_ids]
    risk_spike_ids = np.random.choice(remaining_customers, size=int(num_customers * risk_spike_rate), replace=False)
    
    for _, row in df.iterrows():
        c_id = row['Customer_ID']
        is_anomaly = c_id in anomaly_ids
        is_risk_spike = c_id in risk_spike_ids
        
        # Base values
        curr_bmi = row['bmi']
        curr_charges = row['charges']
        
       
        if is_anomaly:
            row_age = np.random.randint(18, 25)
            row_smoker = 'no'
            row_bmi_base = np.random.uniform(18, 24)
            row_charges_base = np.random.uniform(1000, 3000)
        else:
            row_age = row['age']
            row_smoker = row['smoker']
            row_bmi_base = curr_bmi
            row_charges_base = curr_charges

        curr_bmi = row_bmi_base
        curr_charges = row_charges_base
        
        for month in range(1, 13):
            if month > 1:
                bmi_change = np.random.uniform(-fluctuation_limit, fluctuation_limit)
                charges_change = np.random.uniform(-fluctuation_limit, fluctuation_limit)
                
                curr_bmi = curr_bmi * (1 + bmi_change)
                curr_charges = curr_charges * (1 + charges_change)
            
            if is_risk_spike and month >= 11:
                spike_factor = np.random.uniform(1.2, 1.3)
                curr_charges = curr_charges * spike_factor
                
            if is_anomaly and month == 12:
                curr_charges = np.random.uniform(50000, 100000)
                
            ts_data.append({
                'Customer_ID': c_id,
                'Month': month,
                'age': row_age,
                'sex': row['sex'],
                'bmi': round(curr_bmi, 2),
                'children': row['children'],
                'smoker': row_smoker,
                'region': row['region'],
                'charges': round(curr_charges, 2),
                'Is_Anomaly': 1 if is_anomaly else 0,
                'Is_Spike': 1 if is_risk_spike else 0
            })
            
    # Create DataFrame
    ts_df = pd.DataFrame(ts_data)
    
    # Save to CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    ts_df.to_csv(output_path, index=False)
    print(f"Successfully generated time-series data at {output_path}")
    print(f"Total rows: {len(ts_df)}")
    return ts_df

if __name__ == "__main__":
    input_file = r'e:\INSURANCE_PROJECT\insurance.csv'
    output_file = r'e:\INSURANCE_PROJECT\data\raw\insurance_timeseries.csv'
    
    if os.path.exists(input_file):
        df_result = generate_timeseries_insurance(input_file, output_file)
        print(df_result.head(15))
    else:
        print(f"Error: {input_file} not found.")
