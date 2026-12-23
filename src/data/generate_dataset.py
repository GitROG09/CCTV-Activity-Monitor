# src/data/generate_dataset.py
import os
import pandas as pd
from src.data.caviar_parser import load_all_annotations
from src.data.caviar_state_mapping import map_caviar_state
from src.features.motion_features import extract_window_features

def build_temporal_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    # Apply State Mapping
    raw_df['project_state'] = raw_df['situation'].apply(map_caviar_state)
    
    # Downsample to 5 FPS
    df_5fps = raw_df[raw_df['frame_id'] % 5 == 0].copy()
    
    windows_data = []
    
    # Group by sequence and person to avoid crossing boundaries
    for (video_id, person_id), person_df in df_5fps.groupby(['video_id', 'person_id']):
        person_df = person_df.sort_values('frame_id')
        
        if person_df.empty:
            continue
            
        min_frame = person_df['frame_id'].min()
        max_frame = person_df['frame_id'].max()
        
        # 5 seconds = 125 raw frames. Stride 1 second = 25 raw frames.
        window_size_frames = 125
        stride_frames = 25
        
        for start_frame in range(min_frame, max_frame, stride_frames):
            end_frame = start_frame + window_size_frames
            
            w_df = person_df[(person_df['frame_id'] >= start_frame) & (person_df['frame_id'] < end_frame)]
            
            # Visibility requirement: 20 out of 25 expected downsampled frames
            if len(w_df) < 20:
                continue
                
            # Missing frame policy: Gap > 2 consecutive downsampled frames (15 raw frames)
            max_gap = w_df['frame_id'].diff().max()
            if max_gap > 15:
                continue
                
            # Labeling rules
            total_valid = len(w_df)
            state_counts = w_df['project_state'].value_counts()
            
            r_A = state_counts.get('ACTIVE', 0) / total_valid
            r_I = state_counts.get('IDLE', 0) / total_valid
            
            if r_A >= 0.80:
                final_state = 'ACTIVE'
            elif r_I >= 0.80:
                final_state = 'IDLE'
            else:
                final_state = 'TRANSITION'
                
            # Feature extraction
            features = extract_window_features(w_df)
            
            window_record = {
                'video_id': video_id,
                'person_id': person_id,
                'start_frame': start_frame,
                'end_frame': end_frame,
                'state': final_state
            }
            window_record.update(features)
            windows_data.append(window_record)
            
    return pd.DataFrame(windows_data)

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'raw', 'caviar'))
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'processed'))
    
    print("Loading raw annotations...")
    raw_df = load_all_annotations(base_dir)
    
    print("Building temporal dataset...")
    windows_df = build_temporal_dataset(raw_df)
    
    # Save to disk
    out_path = os.path.join(out_dir, 'windows_dataset.csv')
    windows_df.to_csv(out_path, index=False)
    
    print(f"Dataset saved to: {out_path}")
    print("\n--- DATASET SUMMARY ---")
    print(f"Total Windows: {len(windows_df)}")
    print(windows_df['state'].value_counts())
    
    # Verify eligible dataset for classifier (excluding TRANSITION)
    eligible_df = windows_df[windows_df['state'] != 'TRANSITION']
    print("\n--- ELIGIBLE DATASET (No Transitions) ---")
    print(f"Total Eligible: {len(eligible_df)}")
    print(eligible_df['state'].value_counts())