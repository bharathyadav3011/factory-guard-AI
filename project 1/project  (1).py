import pandas as pd
import numpy as np
import joblib
import time
from flask import Flask, request, jsonify

app = Flask(__name__)

# Preload model upon start to avoid cold-start delays impacting latency
try:
    model = joblib.load('xgboost_production_model.joblib')
    print("Successfully loaded 'xgboost_production_model.joblib'")
except Exception as e:
    print(f"Model load error: {e}")
    model = None

# Using the exact same pre-processing calculations as the Feature Engineering
def create_features(df, target_col='sensor_reading'):
    df[f'{target_col}_lag_1'] = df[target_col].shift(1)
    df[f'{target_col}_lag_2'] = df[target_col].shift(2)
    windows = [1, 6, 12]
    for w in windows:
        df[f'{target_col}_rolling_mean_{w}h'] = df[target_col].rolling(window=w, min_periods=1).mean()
        df[f'{target_col}_rolling_std_{w}h'] = df[target_col].rolling(window=w, min_periods=1).std()
        if w == 1:
            df[f'{target_col}_rolling_std_{w}h'] = df[f'{target_col}_rolling_std_{w}h'].fillna(0)
        df[f'{target_col}_ema_{w}h'] = df[target_col].ewm(span=w, adjust=False).mean()
    return df

@app.route('/predict', methods=['POST'])
def predict():
    start_time = time.time()
    
    if not model:
        return jsonify({'error': 'Prediction model is offline or corrupted.'}), 500

    data = request.get_json()
    
    # For accurate rolling data, API prefers history (e.g. array of last 12 readings)
    if not data or 'history' not in data:
        return jsonify({'error': 'Invalid payload. Expected JSON: {"history": [val1, ..., val12]}'}), 400
        
    history = data['history']
    if not isinstance(history, list) or len(history) < 2:
        return jsonify({'error': 'History payload must contain at least 2 readings for lag calculations'}), 400
        
    # Build a tiny pandas dataframe simulating continuous ingestion
    df = pd.DataFrame({'sensor_reading': history})
    
    # Transform
    df_features = create_features(df)
    
    # Isolate strictly the final row for our prediction target
    latest_features = df_features.iloc[[-1]].copy()
    latest_features.fillna(0, inplace=True) # safety fill for empty rolling windows if history heavily truncated
    
    # Execute Model
    prob = model.predict_proba(latest_features)[0, 1]
    
    # Latency capture
    latency_ms = (time.time() - start_time) * 1000
    
    return jsonify({
        'failure_probability': float(prob),
        'latency_ms': float(latency_ms),
        'latency_check': 'PASS (<50ms)' if latency_ms < 50 else 'FAIL (>50ms)',
        'alert_status': 'HIGH RISK - MAINTENANCE REQUIRED' if prob > 0.85 else 'NORMAL',
    })

if __name__ == '__main__':
    print("Starting Inference API server...")
    # Typically app.run is blocking. It will run on localhost:5000
    app.run(host='0.0.0.0', port=5000, debug=False)
