import pandas as pd
import numpy as np
import joblib

def create_features(df, target_col='sensor_reading'):
    """
    Creates advanced time-series features based on sensor readings.
    Assumes df has a DateTimeIndex or is otherwise ordered correctly.
    """
    # 1. Lag Features (t-1, t-2)
    df[f'{target_col}_lag_1'] = df[target_col].shift(1)
    df[f'{target_col}_lag_2'] = df[target_col].shift(2)
    
    # 2. Rolling Statistics (Mean, Std)
    windows = [1, 6, 12]
    for w in windows:
        # Rolling Mean
        df[f'{target_col}_rolling_mean_{w}h'] = df[target_col].rolling(window=w, min_periods=1).mean()
        
        # Rolling Standard Deviation 
        # Standard deviation needs at least 2 points; min_periods=1 yields NaN for the first element.
        # We fill NaN for 1h window if it exists to avoid dropping initial rows trivially, but strictly 1-period std is 0 or NaN.
        df[f'{target_col}_rolling_std_{w}h'] = df[target_col].rolling(window=w, min_periods=1).std()
        if w == 1:
            df[f'{target_col}_rolling_std_{w}h'] = df[f'{target_col}_rolling_std_{w}h'].fillna(0)
        
        # Exponential Moving Average (EMA)
        # Using span to match the hour windows approx
        df[f'{target_col}_ema_{w}h'] = df[target_col].ewm(span=w, adjust=False).mean()

    return df

if __name__ == "__main__":
    print("Generating sample IoT sensor data...")
    # Generate 30 days of hourly data
    date_rng = pd.date_range(start='2024-01-01', end='2024-01-31', freq='h')
    df = pd.DataFrame(date_rng, columns=['timestamp'])
    df.set_index('timestamp', inplace=True)
    
    # Generate random sensor readings (normal distribution)
    np.random.seed(42)
    df['sensor_reading'] = np.random.normal(loc=150, scale=15, size=(len(date_rng)))
    
    print("Original DataFrame Shape:", df.shape)
    
    print("\nApplying feature engineering (Lags: 1, 2 | Rolling/EMA: 1h, 6h, 12h)...")
    df_features = create_features(df, target_col='sensor_reading')
    
    print("\nSample of generated features (rows 10 to 15 to show rolling values):")
    # Show some rows where all rolling windows have full data
    print(df_features.iloc[10:15].to_string())
    
    print(f"\nFinal feature count: {df_features.shape[1]}")
    
    # Efficient serialization with joblib
    output_model_file = 'engineered_features.joblib'
    print(f"\nSerializing engineered DataFrame to '{output_model_file}' with joblib...")
    joblib.dump(df_features, output_model_file)
    print("Serialization complete.")
    
    # Verify loading
    print("\nVerifying loading of serialized data...")
    loaded_df = joblib.load(output_model_file)
    print(f"Loaded DataFrame Shape: {loaded_df.shape}")
    
    # Output success
    if loaded_df.equals(df_features):
        print("Verification SUCCESS: Loaded data matches the generated features.")
    else:
        print("Verification FAILED: Loaded data does not match.")
