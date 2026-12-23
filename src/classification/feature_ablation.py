# src/classification/feature_ablation.py
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score, precision_score
from src.evaluation.loso_evaluation import generate_loso_splits

def run_ablation_experiment(df: pd.DataFrame):
    feature_sets = {
        "A_All_BBox_Motion": [
            'mean_bbox_width', 'std_bbox_width', 'mean_bbox_height', 'std_bbox_height',
            'mean_velocity', 'median_velocity', 'std_velocity', 'max_velocity',
            'total_distance', 'normalized_distance', 'stationary_ratio'
        ],
        "B_Bounding_Box_Only": [
            'mean_bbox_width', 'std_bbox_width', 'mean_bbox_height', 'std_bbox_height'
        ],
        "D_Normalized_Motion_Only": [
            'normalized_distance', 'stationary_ratio'
        ],
        "F_Pose_Features_Only": [
            'pose_available_ratio', 'wrist_motion_mean', 'wrist_motion_max',
            'elbow_motion_mean', 'upper_body_variance'
        ],
        "G_Fusion_NormalizedMotion_Plus_Pose": [
            'normalized_distance', 'stationary_ratio',
            'pose_available_ratio', 'wrist_motion_mean', 'wrist_motion_max',
            'elbow_motion_mean', 'upper_body_variance'
        ]
    }
    
    print(f"Total evaluated windows: {len(df)}")
    print("=" * 60)
    
    for exp_name, features in feature_sets.items():
        rf_model = RandomForestClassifier(
            n_estimators=300, 
            class_weight="balanced", 
            random_state=42, 
            n_jobs=-1
        )
        
        y_true_all = []
        y_pred_all = []
        
        for train_idx, test_idx, _ in generate_loso_splits(df):
            X_train, y_train = df.loc[train_idx, features], df.loc[train_idx, 'state']
            X_test, y_test = df.loc[test_idx, features], df.loc[test_idx, 'state']
            
            rf_model.fit(X_train, y_train)
            preds = rf_model.predict(X_test)
            
            y_true_all.extend(y_test)
            y_pred_all.extend(preds)
            
        idle_f1 = f1_score(y_true_all, y_pred_all, pos_label='IDLE', zero_division=0)
        idle_recall = recall_score(y_true_all, y_pred_all, pos_label='IDLE', zero_division=0)
        idle_prec = precision_score(y_true_all, y_pred_all, pos_label='IDLE', zero_division=0)
        
        print(f"Experiment: {exp_name}")
        print(f"Features:  {len(features)}")
        print(f"IDLE Precision: {idle_prec:.4f}")
        print(f"IDLE Recall:    {idle_recall:.4f}")
        print(f"IDLE F1-Score:  {idle_f1:.4f}")
        print("-" * 60)

if __name__ == "__main__":
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'processed', 'multimodal_windows_dataset.csv'))
    df = pd.read_csv(data_path)
    
    # Filter out TRANSITION windows for clean state classification
    df = df[df['state'] != 'TRANSITION'].reset_index(drop=True)
    
    print("Executing Multi-Modal Feature Ablation (LOSO)...\n")
    run_ablation_experiment(df)