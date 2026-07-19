import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os
import warnings
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

def load_data(filepath='engineered_features.joblib'):
    df = joblib.load(filepath)
    # Re-apply threshold to get failure_label
    threshold = np.percentile(df['sensor_reading'], 99)
    df['failure_label'] = (df['sensor_reading'] >= threshold).astype(int)
    df.dropna(inplace=True)
    return df

def generate_explanations():
    print("Loading data and production model...")
    df = load_data('engineered_features.joblib')
    X = df.drop(columns=['failure_label'])
    y = df['failure_label']
    
    # Split using same random state to maintain consistency with selection code
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    try:
        model = joblib.load('xgboost_production_model.joblib')
    except FileNotFoundError:
        print("Error: xgboost_production_model.joblib not found. Please run model_selection.py first.")
        return

    print("Initializing SHAP TreeExplainer...")
    # Use TreeExplainer for tree-based models like XGBoost
    explainer = shap.TreeExplainer(model)
    
    # Calculate SHAP values on the test set
    print("Calculating SHAP values...")
    shap_values = explainer(X_test)
    
    # 1. Global Explainability (Summary Plot)
    print("Generating Global SHAP Summary Plot...")
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.savefig('shap_global_summary.png', bbox_inches='tight')
    plt.close()
    print(" -> Saved global explanation to 'shap_global_summary.png'")
    
    # 2. Local Explainability (Why did a specific failure happen?)
    print("\n--- LOCATING A SPECIFIC FAILURE FOR LOCAL EXPLANATION ---")
    
    # Find indices where a failure actually occurred in the test set
    failure_indices = np.where(y_test == 1)[0]
    
    if len(failure_indices) == 0:
         print("No failures found in the test set to explain.")
         return
         
    # Pick the first failure encountered
    target_idx = failure_indices[0]
    original_idx_name = X_test.index[target_idx]
    
    print(f"Explaining target failure at timestamp: {original_idx_name}")
    
    # Generate Local Waterfall plot for this specific failure instance
    plt.figure(figsize=(10, 6))
    # SHAP > 0.39 usually wants slicing like shap_values[target_idx]
    shap.waterfall_plot(shap_values[target_idx], show=False)
    plt.savefig(f'shap_local_failure_{target_idx}.png', bbox_inches='tight')
    plt.close()
    
    print(f" -> Saved local waterfall plot to 'shap_local_failure_{target_idx}.png'")
    
    # 3. Textual Explanation for the Engineer
    base_value = shap_values.base_values[target_idx]
    if isinstance(base_value, np.ndarray):
        base_value = base_value[0]
        
    prediction_value = shap_values.values[target_idx].sum() + base_value
    
    # Extract top 3 features pushing the prediction towards failure (positive SHAP values)
    instance_shap_values = shap_values.values[target_idx]
    feature_names = X_test.columns
    
    # Sort features by their SHAP impact magnitude (highest positive impact first)
    impactful_features = sorted(zip(feature_names, instance_shap_values, X_test.iloc[target_idx]), key=lambda x: x[1], reverse=True)
    
    print("\n[Maintenance Engineer Report - Diagnostic Output]")
    print(f"Status: HIGHEST RISK (Model output log-odds: {prediction_value:.2f})")
    print("Key Drivers pushing the prediction towards Failure:")
    
    for i in range(3):
        feat_name, impact, feat_val = impactful_features[i]
        if impact > 0:
            print(f"  - {feat_name}: Value was {feat_val:.2f} (Attributed Impact Factor: +{impact:.2f})")
            
    print("\nConclusion: Maintenance strongly recommended based on the above leading indicators.")

if __name__ == "__main__":
    generate_explanations()
