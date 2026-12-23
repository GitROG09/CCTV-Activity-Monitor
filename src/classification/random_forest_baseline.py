# src/classification/random_forest_baseline.py
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from src.evaluation.loso_evaluation import generate_loso_splits

def evaluate_baselines(df: pd.DataFrame, feature_cols: list, target_col: str = 'state'):
    """
    Runs LOSO evaluation for both a Naive Majority Classifier and a Random Forest.
    """
    rf_model = RandomForestClassifier(
        n_estimators=300, 
        class_weight="balanced", 
        random_state=42, 
        n_jobs=-1
    )
    
    y_true_all = []
    y_pred_rf_all = []
    y_pred_naive_all = []
    
    # Determine majority class across the whole dataset for the naive baseline
    majority_class = df[target_col].mode()[0]
    
    for train_idx, test_idx, held_out_video in generate_loso_splits(df):
        X_train, y_train = df.loc[train_idx, feature_cols], df.loc[train_idx, target_col]
        X_test, y_test = df.loc[test_idx, feature_cols], df.loc[test_idx, target_col]
        
        # Train and Predict RF
        rf_model.fit(X_train, y_train)
        rf_preds = rf_model.predict(X_test)
        
        # Naive Predictions
        naive_preds = [majority_class] * len(y_test)
        
        y_true_all.extend(y_test)
        y_pred_rf_all.extend(rf_preds)
        y_pred_naive_all.extend(naive_preds)
        
    print("--- MAJORITY BASELINE RESULTS ---")
    print(f"Overall Accuracy: {accuracy_score(y_true_all, y_pred_naive_all):.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy_score(y_true_all, y_pred_naive_all):.4f}")
    
    print("\n--- RANDOM FOREST LOSO RESULTS ---")
    print(classification_report(y_true_all, y_pred_rf_all, target_names=['ACTIVE', 'IDLE']))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true_all, y_pred_rf_all))
    
    assert len(y_true_all) == len(df), "Prediction count mismatch. LOSO dropped samples."

if __name__ == "__main__":
    # 1. Define paths relative to this script
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'processed', 'windows_dataset.csv'))
    
    # 2. Load the generated dataset
    df = pd.read_csv(data_path)
    
    # 3. Strictly drop TRANSITION states for initial training/evaluation
    df = df[df['state'] != 'TRANSITION'].reset_index(drop=True)
    
    # 4. Define the exact 11 baseline features we engineered
    feature_cols = [
        'mean_bbox_width', 'std_bbox_width', 'mean_bbox_height', 'std_bbox_height',
        'mean_velocity', 'median_velocity', 'std_velocity', 'max_velocity',
        'total_distance', 'normalized_distance', 'stationary_ratio'
    ]
    
    # 5. Execute strict LOSO evaluation
    print(f"Initializing strict LOSO evaluation on {len(df)} windows...\n")
    evaluate_baselines(df, feature_cols=feature_cols, target_col='state')