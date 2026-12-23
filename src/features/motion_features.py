# src/features/motion_features.py
import numpy as np
import pandas as pd

def extract_window_features(df_window: pd.DataFrame) -> dict:
    """
    Extracts the original 11 baseline features PLUS advanced normalized features.
    """
    # Sort temporally
    df_window = df_window.sort_values('frame_id').reset_index(drop=True)
    
    # Bounding Box Features
    features = {
        'mean_bbox_width': df_window['w'].mean(),
        'std_bbox_width': df_window['w'].std(),
        'mean_bbox_height': df_window['h'].mean(),
        'std_bbox_height': df_window['h'].std(),
    }
    
    # Calculate intervals
    frame_diff = df_window['frame_id'].diff().dropna()
    actual_time = frame_diff / 25.0
    
    # Spatial displacement
    dx = df_window['xc'].diff().dropna()
    dy = df_window['yc'].diff().dropna()
    dt_dist = np.sqrt(dx**2 + dy**2)
    
    # Raw Velocity
    vt = dt_dist / actual_time
    
    features['mean_velocity'] = vt.mean() if len(vt) > 0 else 0
    features['median_velocity'] = vt.median() if len(vt) > 0 else 0
    features['std_velocity'] = vt.std() if len(vt) > 0 else 0
    features['max_velocity'] = vt.max() if len(vt) > 0 else 0
    
    # Distance
    features['total_distance'] = dt_dist.sum()
    mean_h = features['mean_bbox_height']
    features['normalized_distance'] = features['total_distance'] / mean_h if mean_h > 0 else 0
    
    # Normalized displacement (Camera scale invariant)
    ht = df_window['h'].values[1:]
    ht_minus_1 = df_window['h'].values[:-1]
    
    with np.errstate(divide='ignore', invalid='ignore'):
        dt_norm = (2 * dt_dist) / (ht + ht_minus_1)
        dt_norm = dt_norm.fillna(0)
    
    stationary_intervals = (dt_norm < 0.05).sum()
    features['stationary_ratio'] = stationary_intervals / len(dt_norm) if len(dt_norm) > 0 else 0
    
    # --- NEW ADVANCED NORMALIZED FEATURES ---
    # Normalized Velocity (Speed relative to person size)
    vt_norm = dt_norm / actual_time
    features['normalized_velocity_mean'] = vt_norm.mean() if len(vt_norm) > 0 else 0
    features['normalized_velocity_std'] = vt_norm.std() if len(vt_norm) > 0 else 0
    features['normalized_velocity_max'] = vt_norm.max() if len(vt_norm) > 0 else 0
    
    return features