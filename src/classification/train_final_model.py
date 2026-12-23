# src/classification/train_final_model.py
import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

def export_model():
    # 1. Define paths
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'processed', 'windows_dataset.csv'))
    models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models'))
    os.makedirs(models_dir, exist_ok=True)
    
    # 2. Load dataset and filter transitions
    print("Loading dataset...")
    df = pd.read_csv(data_path)
    df = df[df['state'] != 'TRANSITION'].reset_index(drop=True)
    
    # 3. Select our winning features (Experiment D)
    features = ['normalized_distance', 'stationary_ratio']
    X = df[features]
    y = df['state']
    
    # 4. Train the final model on ALL eligible data
    print(f"Training Random Forest on {len(df)} samples...")
    rf_model = RandomForestClassifier(
        n_estimators=300, 
        class_weight="balanced", 
        random_state=42, 
        n_jobs=-1
    )
    rf_model.fit(X, y)
    
    # 5. Save the model and the feature list
    model_path = os.path.join(models_dir, 'activity_rf_model.pkl')
    
    export_data = {
        'model': rf_model,
        'features': features
    }
    
    joblib.dump(export_data, model_path)
    print(f"Model successfully saved to {model_path}")

if __name__ == "__main__":
    export_model()