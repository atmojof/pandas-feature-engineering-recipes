import os
import sys
import numpy as np
import pandas as pd

# Add the parent directory to python path to import modules correctly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recipes.missing_values.imputers import impute_numerical_simple, impute_categorical_simple, impute_conditional_group
from recipes.categorical_encoding.encoders import one_hot_encode, frequency_encode, target_encode_with_smoothing
from recipes.numerical_scaling.scalers import standard_scaler, min_max_scaler, log_transform, clip_outliers_iqr
from recipes.datetime_features.time_extractor import parse_and_extract_base, encode_cyclical_time
from recipes.aggregations.group_aggregates import create_historical_aggregates, create_cumulative_sums, create_lag_features

def generate_mock_dataset(n_rows=100, seed=42):
    """
    Generates a realistic mock dataset containing:
    - Missing data (both numerical and categorical)
    - Skewed distributions and outliers
    - Datetime strings
    - High-cardinality and low-cardinality categories
    - A target variable for target encoding
    """
    np.random.seed(seed)
    
    # 1. Base user demographics
    user_ids = [f"USR-{i:03d}" for i in range(1, 21)]  # 20 distinct users
    user_pool = np.random.choice(user_ids, size=n_rows)
    
    # Map users to a device type to enable group conditional imputation
    # (e.g. tablet users might be older or spend differently)
    device_types = ['Mobile', 'Desktop', 'Tablet']
    user_devices = {uid: np.random.choice(device_types) for uid in user_ids}
    devices = [user_devices[uid] for uid in user_pool]
    
    # Randomly inject NaNs into devices (categorical missing values)
    devices = [dev if np.random.rand() > 0.15 else None for dev in devices]
    
    # 2. Numeric fields: Age (with NaNs) and Purchase Amount (with outliers & skewness)
    user_ages = {uid: np.random.randint(18, 65) for uid in user_ids}
    ages = [user_ages[uid] if np.random.rand() > 0.1 else np.nan for uid in user_pool]
    
    # Purchase Amount: log-normal distribution to create skewness and outliers
    purchase_amounts = np.random.lognormal(mean=4.0, sigma=1.0, size=n_rows).round(2)
    # Inject one massive outlier
    purchase_amounts[0] = 3500.00
    
    # 3. Datetime field
    date_range = pd.date_range(start='2026-01-01 08:00:00', end='2026-03-31 22:00:00', periods=n_rows)
    # Convert to string to simulate raw database/CSV dumps
    timestamps = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in date_range]
    
    # 4. Loyalty tiers (categorical) and Target Variable (Churned - 0 or 1)
    loyalty_tiers = np.random.choice(['Bronze', 'Silver', 'Gold'], size=n_rows, p=[0.5, 0.3, 0.2])
    churned = np.random.choice([0, 1], size=n_rows, p=[0.7, 0.3])
    
    # Assemble DataFrame
    df = pd.DataFrame({
        'user_id': user_pool,
        'purchase_time': timestamps,
        'device_type': devices,
        'age': ages,
        'amount': purchase_amounts,
        'loyalty_tier': loyalty_tiers,
        'churned': churned
    })
    
    return df

def main():
    print("=== PANDAS FEATURE ENGINEERING PIPELINE ===")
    
    # Paths setup
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    datasets_dir = os.path.join(base_dir, 'datasets')
    os.makedirs(datasets_dir, exist_ok=True)
    
    # Generate and save raw dataset
    raw_path = os.path.join(datasets_dir, 'raw_customer_activity.csv')
    print(f"Generating mock dataset ({raw_path})...")
    df_raw = generate_mock_dataset(n_rows=150)
    df_raw.to_csv(raw_path, index=False)
    print(f"Raw shape: {df_raw.shape}")
    print(df_raw.head())
    
    # -------------------------------------------------------------------------
    # STEP 1: Handling Missing Values
    # -------------------------------------------------------------------------
    print("\n--- Step 1: Imputing Missing Values ---")
    df_step1 = df_raw.copy()
    
    # Simple imputation: Age median
    print("Imputing Age with global median...")
    df_step1 = impute_numerical_simple(df_step1, columns=['age'], strategy='median')
    
    # Simple imputation: Device type with constant
    print("Imputing Device Type with 'Missing' label...")
    df_step1 = impute_categorical_simple(df_step1, columns=['device_type'], fill_value='Missing')
    
    # Check that missing values are resolved
    print(f"Missing values count after Step 1:\n{df_step1[['age', 'device_type']].isnull().sum()}")

    # -------------------------------------------------------------------------
    # STEP 2: Outlier Handling & Numerical Transformations
    # -------------------------------------------------------------------------
    print("\n--- Step 2: Numerical Scaling & Outliers ---")
    df_step2 = df_step1.copy()
    
    # Outlier clipping
    print("Capping extreme transaction amounts via IQR...")
    # View max before clipping
    max_before = df_step2['amount'].max()
    df_step2 = clip_outliers_iqr(df_step2, columns=['amount'], threshold=1.5)
    max_after = df_step2['amount'].max()
    print(f"Amount max: before = {max_before} -> after = {max_after}")
    
    # Log transformation
    print("Applying Log1p transform to Amount to normalize skewness...")
    df_step2 = log_transform(df_step2, columns=['amount'])
    
    # Standardization & MinMax Scaling
    print("Standardizing Age and MinMax scaling Amount...")
    df_step2 = standard_scaler(df_step2, columns=['age'])
    df_step2 = min_max_scaler(df_step2, columns=['amount'])
    
    print(df_step2[['age_standardized', 'amount_log', 'amount_minmax']].head())

    # -------------------------------------------------------------------------
    # STEP 3: Datetime Feature Engineering
    # -------------------------------------------------------------------------
    print("\n--- Step 3: Datetime Features & Cyclical Encoding ---")
    df_step3 = df_step2.copy()
    
    # Base datetime features
    print("Extracting calendar components...")
    df_step3 = parse_and_extract_base(df_step3, datetime_col='purchase_time')
    
    # Cyclical hour encoding
    print("Encoding Hour of Day cyclically using sin/cos...")
    df_step3 = encode_cyclical_time(df_step3, col='purchase_time_hour', max_val=24)
    
    # Cyclical month encoding
    print("Encoding Month of Year cyclically...")
    df_step3 = encode_cyclical_time(df_step3, col='purchase_time_month', max_val=12)
    
    print(df_step3[['purchase_time_hour', 'purchase_time_hour_sin', 'purchase_time_hour_cos']].head())

    # -------------------------------------------------------------------------
    # STEP 4: Historical Aggregations & Lag Features
    # -------------------------------------------------------------------------
    print("\n--- Step 4: Group Aggregations & Shift Lags ---")
    df_step4 = df_step3.copy()
    
    # Historical average spend per user
    print("Calculating average historical spend per user...")
    df_step4 = create_historical_aggregates(df_step4, group_col='user_id', target_col='amount', agg_funcs=['mean', 'sum'])
    
    # Cumulative running sum of purchase spend
    print("Calculating cumulative purchase spend trajectory per user...")
    df_step4 = create_cumulative_sums(df_step4, group_col='user_id', sort_col='purchase_time', target_col='amount')
    
    # Lag feature: previous purchase amount
    print("Creating lag feature for previous purchase amount per user...")
    df_step4 = create_lag_features(df_step4, group_col='user_id', sort_col='purchase_time', target_col='amount', lag_periods=1)
    
    # Impute the first lag purchase (which is naturally NaN) with 0
    df_step4['user_id_amount_lag_1'] = df_step4['user_id_amount_lag_1'].fillna(0.0)
    
    print(df_step4[['user_id', 'purchase_time', 'amount', 'user_id_amount_cumsum', 'user_id_amount_lag_1']].head(10))

    # -------------------------------------------------------------------------
    # STEP 5: Categorical Encoding
    # -------------------------------------------------------------------------
    print("\n--- Step 5: Categorical Encoding ---")
    df_step5 = df_step4.copy()
    
    # Frequency encode user_id (representing activity counts as frequency)
    print("Frequency encoding User IDs...")
    df_step5 = frequency_encode(df_step5, columns=['user_id'])
    
    # Target encode loyalty_tier based on Churned target
    print("Applying smoothed target encoding to Loyalty Tiers based on Churn rate...")
    df_step5 = target_encode_with_smoothing(df_step5, col='loyalty_tier', target_col='churned', m_smoothing=5.0)
    
    # One-hot encode device_type and loyalty_tier
    print("One-hot encoding Device Type and Loyalty Tier...")
    df_final = one_hot_encode(df_step5, columns=['device_type', 'loyalty_tier'], drop_first=True)
    
    # -------------------------------------------------------------------------
    # FINALIZE
    # -------------------------------------------------------------------------
    print("\n--- Pipeline Complete! ---")
    print(f"Final Dataframe Shape: {df_final.shape}")
    
    # Save processed features
    processed_path = os.path.join(datasets_dir, 'model_ready_features.csv')
    df_final.to_csv(processed_path, index=False)
    print(f"Model-ready features saved to: {processed_path}")
    print("\nSample columns in final dataset:")
    print(list(df_final.columns)[:15])

if __name__ == "__main__":
    main()
