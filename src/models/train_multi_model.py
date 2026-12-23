# src/models/train_multi_model.py
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def train_model():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    data_path = os.path.join(project_root, 'data', 'processed', 'multi_dataset_features.pkl')
    model_path = os.path.join(project_root, 'models', 'activity_rf_model.pkl')
    
    print("Loading multi-modal feature dataset...")
    dataset = joblib.load(data_path)
    df = dataset['data']
    features = dataset['features']
    target = dataset['target']
    
    print(f"Feature Space: {features}")
    
    X = df[features]
    y = df[target]
    
    # Stratified split ensures both ACTIVE and IDLE are represented fairly
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"\nTraining Multi-Modal Random Forest on {len(X_train)} temporal windows...")
    
    # Upgraded hyper-parameters for 5D data
    rf_model = RandomForestClassifier(
        n_estimators=150, 
        max_depth=12, 
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = rf_model.predict(X_test)
    
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred))
    
    print("\n--- Feature Importances ---")
    importances = rf_model.feature_importances_
    for feat, imp in zip(features, importances):
        # Multiplies by 100 for percentage readability
        print(f"{feat}: {imp * 100:.2f}%")
        
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump({
        'model': rf_model,
        'features': features
    }, model_path)
    
    print(f"\n[SUCCESS] Upgraded Multi-Modal Model saved to {model_path}")

if __name__ == "__main__":
    train_model()