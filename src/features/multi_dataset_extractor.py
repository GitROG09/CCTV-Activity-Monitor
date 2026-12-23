# src/features/multi_dataset_extractor.py
import os
import sys
import numpy as np
import pandas as pd
import joblib

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

try:
    from src.data.caviar_parser import load_all_annotations as load_caviar_data
except ImportError:
    from src.data.caviar_parser import load_all_caviar_xmls as load_caviar_data
    
from src.data.virat_parser import load_all_virat_annotations as load_virat_data

def compute_window_features(window_df: pd.DataFrame) -> dict:
    xc, yc, w, h = window_df['xc'].values, window_df['yc'].values, window_df['w'].values, window_df['h'].values
    
    # 1. Standard Spatial Features
    dx, dy = np.diff(xc), np.diff(yc)
    dt_dist = np.sqrt(dx**2 + dy**2)
    mean_h = np.mean(h)
    norm_dist = np.sum(dt_dist) / mean_h if mean_h > 0 else 0.0
    
    ht, ht_minus_1 = h[1:], h[:-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        dt_norm = np.nan_to_num((2 * dt_dist) / (ht + ht_minus_1), 0.0)
    stat_ratio = np.sum(dt_norm < 0.05) / len(dt_norm) if len(dt_norm) > 0 else 1.0
    
    # 2. NEW: Kinematic Features (Aggregated mean over the 5-frame window)
    l_angle = window_df['left_elbow_angle'].mean() if 'left_elbow_angle' in window_df else 0.0
    r_angle = window_df['right_elbow_angle'].mean() if 'right_elbow_angle' in window_df else 0.0
    pose_conf = window_df['pose_confidence'].mean() if 'pose_confidence' in window_df else 0.0
    
    return {
        'normalized_distance': norm_dist,
        'stationary_ratio': stat_ratio,
        'left_elbow_angle': l_angle,
        'right_elbow_angle': r_angle,
        'pose_confidence': pose_conf
    }

def extract_features_from_dataset(df: pd.DataFrame, dataset_name: str, window_size: int = 5) -> pd.DataFrame:
    feature_rows = []
    for (video_id, person_id), group in df.groupby(['video_id', 'person_id']):
        downsampled = group.sort_values('frame_id').iloc[::5].copy()
        if len(downsampled) < window_size: continue
            
        for i in range(len(downsampled) - window_size + 1):
            window = downsampled.iloc[i : i + window_size]
            feats = compute_window_features(window)
            
            last_row = window.iloc[-1]
            situation, movement = str(last_row.get('situation', '')).lower(), str(last_row.get('movement', '')).lower()
            
            if dataset_name == 'caviar':
                label = 'ACTIVE' if any(x in situation for x in ['walk', 'run', 'move', 'exit', 'enter']) or any(x in movement for x in ['walking', 'running', 'active', 'moving']) else 'IDLE'
            elif dataset_name == 'virat':
                label = 'ACTIVE' if feats['normalized_distance'] > 0.12 else 'IDLE'
            else: label = 'IDLE'
                
            feature_rows.append({
                'dataset': dataset_name, 'video_id': video_id, 'person_id': person_id,
                'normalized_distance': feats['normalized_distance'],
                'stationary_ratio': feats['stationary_ratio'],
                'left_elbow_angle': feats['left_elbow_angle'],
                'right_elbow_angle': feats['right_elbow_angle'],
                'pose_confidence': feats['pose_confidence'],
                'activity_label': label
            })
    return pd.DataFrame(feature_rows)

def build_combined_dataset():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    processed_dir = os.path.join(project_root, 'data', 'processed')
    
    print("Loading raw annotations...")
    caviar_df = load_caviar_data(os.path.join(project_root, 'data', 'raw', 'caviar'))
    caviar_df['dataset'] = 'caviar'
    
    virat_df = load_virat_data(os.path.join(project_root, 'data', 'raw', 'virat'))
    virat_df['dataset'] = 'virat'
    
    raw_df = pd.concat([caviar_df, virat_df], ignore_index=True)
    
    pose_path = os.path.join(processed_dir, 'multi_dataset_kinematic_features.parquet')
    if os.path.exists(pose_path):
        print("Merging Kinematic Pose Features...")
        pose_df = pd.read_parquet(pose_path)
        # Drop duplicates if any, then merge
        pose_df = pose_df.drop_duplicates(subset=['dataset', 'video_id', 'frame_id', 'person_id'])
        raw_df = pd.merge(raw_df, pose_df, on=['dataset', 'video_id', 'frame_id', 'person_id'], how='left')
        raw_df.fillna({'left_elbow_angle': 0.0, 'right_elbow_angle': 0.0, 'pose_confidence': 0.0}, inplace=True)
        
    print("Extracting Temporal Windows...")
    caviar_feats = extract_features_from_dataset(raw_df[raw_df['dataset'] == 'caviar'], 'caviar')
    virat_feats = extract_features_from_dataset(raw_df[raw_df['dataset'] == 'virat'], 'virat')
    
    final_df = pd.concat([caviar_feats, virat_feats], ignore_index=True)
    out_path = os.path.join(processed_dir, 'multi_dataset_features.pkl')
    
    joblib.dump({
        'data': final_df,
        'features': ['normalized_distance', 'stationary_ratio', 'left_elbow_angle', 'right_elbow_angle', 'pose_confidence'],
        'target': 'activity_label'
    }, out_path)
    
    print(f"\n[SUCCESS] Fused Multi-Modal dataset saved to {out_path}")
    print(final_df.groupby('dataset')['activity_label'].value_counts())

if __name__ == "__main__":
    build_combined_dataset()