# src/detection/run_prototype.py
import os
import cv2
import joblib
import pandas as pd
import numpy as np
from collections import defaultdict
from ultralytics import YOLO

def compute_live_features(history):
    if len(history) < 2:
        return None
        
    arr = np.array(history)
    xc, yc, w, h = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    
    dx = np.diff(xc)
    dy = np.diff(yc)
    dt_dist = np.sqrt(dx**2 + dy**2)
    
    mean_h = np.mean(h)
    norm_dist = np.sum(dt_dist) / mean_h if mean_h > 0 else 0
    
    ht = h[1:]
    ht_minus_1 = h[:-1]
    
    with np.errstate(divide='ignore', invalid='ignore'):
        dt_norm = (2 * dt_dist) / (ht + ht_minus_1)
        dt_norm = np.nan_to_num(dt_norm, 0)
        
    stat_ratio = np.sum(dt_norm < 0.05) / len(dt_norm) if len(dt_norm) > 0 else 0
    
    return pd.DataFrame([[norm_dist, stat_ratio]], columns=['normalized_distance', 'stationary_ratio'])

def process_video():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    model_path = os.path.join(project_root, 'models', 'activity_rf_model.pkl')
    
    # --- UPDATED: Pointing to the new high-res VIRAT dataset ---
    # --- SWAPPED: Pointing back to the low-res CAVIAR dataset ---
    input_video_path = os.path.join(project_root, 'data', 'raw', 'caviar', 'Browse_WhileWaiting1', 'Browse_WhileWaiting1.mpg')
    output_video_path = os.path.join(project_root, 'outputs', 'videos', 'prototype_output2.mp4')
    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
    
    print(f"Loading model from {model_path}...")
    rf_data = joblib.load(model_path)
    activity_model = rf_data['model']
    feature_cols = rf_data['features']
    
    print("Initializing YOLOv8s...")
    yolo_model = YOLO('yolov8s.pt') 
    
    # --- TWEAK: Relaxed confidence to 0.10 to catch people consistently ---
    tracker_yaml = os.path.join(project_root, 'custom_tracker.yaml')
    with open(tracker_yaml, 'w') as f:
        f.write("tracker_type: bytetrack\n")
        f.write("track_high_thresh: 0.10\n") 
        f.write("track_low_thresh: 0.02\n")
        f.write("new_track_thresh: 0.10\n")
        f.write("match_thresh: 0.9\n")
        f.write("track_buffer: 150\n") # Very forgiving memory
        f.write("fuse_score: True\n")
    
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {input_video_path}. Check if the filename matches what you downloaded!")
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    track_history = defaultdict(list)
    track_states = defaultdict(lambda: "INITIALIZING")
    frame_count = 0
    
    print(f"Processing {input_video_path}...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        results = yolo_model.track(
            frame, 
            persist=True, 
            classes=[0], 
            conf=0.10, 
            imgsz=640,
            tracker=tracker_yaml,
            verbose=False
        )
        
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xywh.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            for box, track_id in zip(boxes, track_ids):
                # --- NEW: Record EVERY frame so the track never breaks ---
                track_history[track_id].append(box.tolist())
                
                # Keep a rolling buffer of 25 frames (1 second)
                if len(track_history[track_id]) > 25:
                    track_history[track_id].pop(0)
                
                # If we have a full second of history, slice it and predict!
                if len(track_history[track_id]) == 25:
                    # Pull every 5th frame to perfectly match how the model was trained
                    sampled_history = track_history[track_id][::5] 
                    
                    features_df = compute_live_features(sampled_history)
                    if features_df is not None:
                        features_df = features_df[feature_cols]
                        predicted_state = activity_model.predict(features_df)[0]
                        track_states[track_id] = predicted_state
                
                current_state = track_states[track_id]
                xc, yc, w, h = box
                x1, y1 = int(xc - w/2), int(yc - h/2)
                x2, y2 = int(xc + w/2), int(yc + h/2)
                
                color = (0, 255, 0) if current_state == "ACTIVE" else (0, 0, 255) if current_state == "IDLE" else (160, 160, 160)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"ID: {track_id} | {current_state}"
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(frame, (x1, max(0, y1 - 18)), (x1 + lw + 4, max(18, y1)), color, -1)
                cv2.putText(frame, label, (x1 + 2, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        out.write(frame)
        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames...")

    cap.release()
    out.release()
    print(f"\nRender complete. Saved to {output_video_path}")

if __name__ == "__main__":
    process_video()