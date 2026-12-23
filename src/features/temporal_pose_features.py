# src/features/temporal_pose_features.py
import os
import pandas as pd
import numpy as np

def extract_window_pose_features(w_pose_df: pd.DataFrame, expected_frames: int = 25) -> dict:
    """
    Extracts joint motion and articulation features over a window.
    """
    n_pose = len(w_pose_df)
    features = {
        'pose_available_ratio': n_pose / expected_frames,
        'wrist_motion_mean': 0.0,
        'wrist_motion_max': 0.0,
        'elbow_motion_mean': 0.0,
        'upper_body_variance': 0.0
    }
    
    if n_pose < 3:
        return features
        
    w_pose_df = w_pose_df.sort_values('frame_id').reset_index(drop=True)
    
    # Time diff in seconds (assuming 25 raw FPS)
    frame_diff = w_pose_df['frame_id'].diff().dropna()
    dt = frame_diff / 25.0
    
    # Left & Right wrist displacement (normalized coords)
    dlw = np.sqrt(w_pose_df['l_wrist_x'].diff().dropna()**2 + w_pose_df['l_wrist_y'].diff().dropna()**2)
    drw = np.sqrt(w_pose_df['r_wrist_x'].diff().dropna()**2 + w_pose_df['r_wrist_y'].diff().dropna()**2)
    
    # Left & Right elbow displacement
    dle = np.sqrt(w_pose_df['l_elbow_x'].diff().dropna()**2 + w_pose_df['l_elbow_y'].diff().dropna()**2)
    dre = np.sqrt(w_pose_df['r_elbow_x'].diff().dropna()**2 + w_pose_df['r_elbow_y'].diff().dropna()**2)
    
    # Velocities
    v_wrist = (dlw + drw) / (2.0 * dt)
    v_elbow = (dle + dre) / (2.0 * dt)
    
    features['wrist_motion_mean'] = float(v_wrist.mean()) if len(v_wrist) > 0 else 0.0
    features['wrist_motion_max'] = float(v_wrist.max()) if len(v_wrist) > 0 else 0.0
    features['elbow_motion_mean'] = float(v_elbow.mean()) if len(v_elbow) > 0 else 0.0
    
    # Spatial joint variance across the window (movement spread)
    joint_cols = ['l_shoulder_x', 'l_shoulder_y', 'r_shoulder_x', 'r_shoulder_y',
                  'l_elbow_x', 'l_elbow_y', 'r_elbow_x', 'r_elbow_y',
                  'l_wrist_x', 'l_wrist_y', 'r_wrist_x', 'r_wrist_y']
    features['upper_body_variance'] = float(w_pose_df[joint_cols].var().mean())
    
    return features

def generate_multimodal_dataset():
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'processed'))
    windows_path = os.path.join(data_dir, 'windows_dataset.csv')
    pose_path = os.path.join(data_dir, 'pose_annotations.csv')
    
    df_windows = pd.read_csv(windows_path)
    df_pose = pd.read_csv(pose_path)
    
    # Clean person_id data types to ensure exact merge match
    df_windows['person_id'] = df_windows['person_id'].astype(str)
    df_pose['person_id'] = df_pose['person_id'].astype(str)
    
    pose_features_list = []
    
    for _, row in df_windows.iterrows():
        v_id = row['video_id']
        p_id = row['person_id']
        s_frame = row['start_frame']
        e_frame = row['end_frame']
        
        # Filter pose entries for this specific window
        w_pose = df_pose[
            (df_pose['video_id'] == v_id) &
            (df_pose['person_id'] == p_id) &
            (df_pose['frame_id'] >= s_frame) &
            (df_pose['frame_id'] < e_frame)
        ]
        
        feats = extract_window_pose_features(w_pose)
        pose_features_list.append(feats)
        
    df_pose_feats = pd.DataFrame(pose_features_list)
    df_combined = pd.concat([df_windows, df_pose_feats], axis=1)
    
    out_path = os.path.join(data_dir, 'multimodal_windows_dataset.csv')
    df_combined.to_csv(out_path, index=False)
    print(f"Combined dataset saved to {out_path} ({len(df_combined)} rows)")

if __name__ == "__main__":
    generate_multimodal_dataset()