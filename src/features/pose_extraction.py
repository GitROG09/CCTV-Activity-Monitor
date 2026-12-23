# src/features/pose_extraction.py
import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request

try:
    from src.data.caviar_parser import load_all_annotations as load_caviar_data
except ImportError:
    from src.data.caviar_parser import load_all_caviar_xmls as load_caviar_data
    
from src.data.virat_parser import load_all_virat_annotations as load_virat_data

def calculate_joint_angle(p_a: np.ndarray, p_b: np.ndarray, p_c: np.ndarray) -> float:
    v1, v2 = p_a - p_b, p_c - p_b
    norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0: return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0))))

def process_dataset(df: pd.DataFrame, base_dir: str, dataset_name: str, detector) -> list:
    records = []
    videos = df['video_id'].unique()
    print(f"\n--- Processing {dataset_name.upper()} Dataset ({len(videos)} videos) ---")
    
    for video_id in videos:
        video_df = df[df['video_id'] == video_id].copy()
        
        video_path = os.path.join(base_dir, video_id, f"{video_id}.mpg")
        if not os.path.exists(video_path):
            video_path = os.path.join(base_dir, f"{video_id}.mpg")
            if not os.path.exists(video_path):
                continue
                
        cap = cv2.VideoCapture(video_path)
        frame_idx = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
                
            frame_annotations = video_df[video_df['frame_id'] == frame_idx]
            
            for _, row in frame_annotations.iterrows():
                person_id, xc, yc, w, h = row['person_id'], row['xc'], row['yc'], row['w'], row['h']
                
                # Zero-Imputation Defaults
                l_angle, r_angle, conf = 0.0, 0.0, 0.0
                l_wrist_x, l_wrist_y, r_wrist_x, r_wrist_y = 0.0, 0.0, 0.0, 0.0
                
                # Skip pose extraction if the person is too small (< 43 pixels)
                if h >= 43:
                    pad_x, pad_y = int(w * 0.1), int(h * 0.1)
                    x1, y1 = max(0, int(xc - w/2) - pad_x), max(0, int(yc - h/2) - pad_y)
                    x2, y2 = min(frame.shape[1], int(xc + w/2) + pad_x), min(frame.shape[0], int(yc + h/2) + pad_y)
                    
                    if x2 > x1 and y2 > y1:
                        crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                        results = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
                        
                        if results.pose_landmarks:
                            lm = results.pose_landmarks[0]
                            conf = getattr(lm[15], 'visibility', 1.0)
                            if conf > 0.4:
                                l_sh, l_el, l_wr = np.array([lm[11].x, lm[11].y]), np.array([lm[13].x, lm[13].y]), np.array([lm[15].x, lm[15].y])
                                r_sh, r_el, r_wr = np.array([lm[12].x, lm[12].y]), np.array([lm[14].x, lm[14].y]), np.array([lm[16].x, lm[16].y])
                                
                                l_angle = calculate_joint_angle(l_sh, l_el, l_wr)
                                r_angle = calculate_joint_angle(r_sh, r_el, r_wr)
                                l_wrist_x, l_wrist_y = lm[15].x, lm[15].y
                                r_wrist_x, r_wrist_y = lm[16].x, lm[16].y
                
                records.append({
                    'dataset': dataset_name, 'video_id': video_id, 'frame_id': frame_idx, 'person_id': person_id,
                    'left_elbow_angle': l_angle, 'right_elbow_angle': r_angle,
                    'l_wrist_x': l_wrist_x, 'l_wrist_y': l_wrist_y,
                    'r_wrist_x': r_wrist_x, 'r_wrist_y': r_wrist_y,
                    'pose_confidence': conf
                })
            frame_idx += 1
        cap.release()
    return records

def extract_kinematic_poses():
    model_path = os.path.join(os.path.dirname(__file__), 'pose_landmarker_full.task')
    if not os.path.exists(model_path):
        urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task", model_path)
        
    options = vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=model_path), output_segmentation_masks=False, num_poses=1)
    detector = vision.PoseLandmarker.create_from_options(options)
    
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    out_dir = os.path.join(project_root, 'data', 'processed')
    
    all_records = []
    
    caviar_dir = os.path.join(project_root, 'data', 'raw', 'caviar')
    if os.path.exists(caviar_dir):
        all_records.extend(process_dataset(load_caviar_data(caviar_dir), caviar_dir, 'caviar', detector))
        
    virat_dir = os.path.join(project_root, 'data', 'raw', 'virat')
    if os.path.exists(virat_dir):
        all_records.extend(process_dataset(load_virat_data(virat_dir), virat_dir, 'virat', detector))
        
    detector.close()
    
    if all_records:
        pose_df = pd.DataFrame(all_records)
        out_path = os.path.join(out_dir, 'multi_dataset_kinematic_features.parquet')
        pose_df.to_parquet(out_path, index=False)
        print(f"\n[SUCCESS] Saved {len(pose_df)} kinematic records to {out_path}")
        print(pose_df.groupby('dataset')['pose_confidence'].mean())

if __name__ == "__main__":
    extract_kinematic_poses()