from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import tempfile
import time
from typing import Callable, Sequence

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_FEATURES = {
    "normalized_distance",
    "stationary_ratio",
    "left_elbow_angle",
    "right_elbow_angle",
    "pose_confidence",
}


@dataclass(frozen=True)
class ProcessingSummary:
    output_path: Path
    frames_processed: int
    unique_people: int
    fps: float
    elapsed_seconds: float


def calculate_joint_angle(
    p_a: np.ndarray,
    p_b: np.ndarray,
    p_c: np.ndarray,
) -> float:
    v1, v2 = p_a - p_b, p_c - p_b
    norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    cosine = np.dot(v1, v2) / (norm1 * norm2)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def compute_live_spatial_features(
    history: Sequence[Sequence[float]],
) -> tuple[float, float]:
    if len(history) < 2:
        return 0.0, 0.0

    arr = np.asarray(history, dtype=float)
    xc, yc, _, heights = arr.T
    xc_smooth = pd.Series(xc).ewm(span=5, adjust=False).mean().to_numpy()
    yc_smooth = pd.Series(yc).ewm(span=5, adjust=False).mean().to_numpy()
    distances = np.hypot(np.diff(xc_smooth), np.diff(yc_smooth))

    mean_height = float(np.mean(heights))
    normalized_distance = float(np.sum(distances) / mean_height) if mean_height > 0 else 0.0

    adjacent_heights = heights[1:] + heights[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized_steps = np.nan_to_num((2 * distances) / adjacent_heights, nan=0.0, posinf=0.0)
    stationary_ratio = float(np.mean(normalized_steps < 0.05)) if len(normalized_steps) else 0.0
    return normalized_distance, stationary_ratio


def build_feature_vector(
    feature_values: dict[str, float],
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    unsupported = set(feature_columns) - SUPPORTED_FEATURES
    if unsupported:
        raise ValueError(f"The activity model uses unsupported features: {sorted(unsupported)}")
    missing = set(feature_columns) - feature_values.keys()
    if missing:
        raise ValueError(f"Missing activity-model features: {sorted(missing)}")
    return pd.DataFrame([[feature_values[name] for name in feature_columns]], columns=feature_columns)


def get_homography_matrix(frame_w: int, frame_h: int, radar_size: int = 400) -> np.ndarray:
    if frame_w <= 0 or frame_h <= 0 or radar_size <= 0:
        raise ValueError("Frame dimensions and radar size must be positive.")
    source_points = np.float32([
        [0, frame_h * 0.10],
        [frame_w, frame_h * 0.10],
        [frame_w, frame_h],
        [0, frame_h],
    ])
    target_points = np.float32([
        [0, 0],
        [radar_size, 0],
        [radar_size, radar_size],
        [0, radar_size],
    ])
    import cv2

    return cv2.getPerspectiveTransform(source_points, target_points)


def get_bev_point(x_center: float, y_bottom: int, homography: np.ndarray) -> tuple[int, int]:
    import cv2

    point = np.array([[[x_center, y_bottom]]], dtype=np.float32)
    warped = cv2.perspectiveTransform(point, homography)
    return int(warped[0][0][0]), int(warped[0][0][1])


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    confidence_threshold: float,
    track_buffer: int,
    progress_callback: Callable[[int, int], None] | None = None,
) -> ProcessingSummary:
    import cv2
    import joblib
    from ultralytics import YOLO

    input_path = Path(input_path)
    output_path = Path(output_path)
    model_path = PROJECT_ROOT / "models" / "activity_rf_model.pkl"
    yolo_weights = PROJECT_ROOT / "yolov8s.pt"
    pose_model_path = PROJECT_ROOT / "pose_landmarker_full.task"

    for required_file in (input_path, model_path, yolo_weights):
        if not required_file.is_file():
            raise FileNotFoundError(f"Required file not found: {required_file}")

    model_data = joblib.load(model_path)
    if not isinstance(model_data, dict) or "model" not in model_data or "features" not in model_data:
        raise ValueError("The activity model file must contain 'model' and 'features' entries.")
    activity_model = model_data["model"]
    feature_columns = list(model_data["features"])
    pose_features = {"left_elbow_angle", "right_elbow_angle", "pose_confidence"}
    needs_pose = bool(set(feature_columns) & pose_features)
    if needs_pose and not pose_model_path.is_file():
        raise FileNotFoundError(f"Required file not found: {pose_model_path}")
    build_feature_vector(
        {
            "normalized_distance": 0.0,
            "stationary_ratio": 0.0,
            "left_elbow_angle": 0.0,
            "right_elbow_angle": 0.0,
            "pose_confidence": 0.0,
        },
        feature_columns,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tracker_path: str | None = None
    detector = None
    capture = None
    writer = None
    failed = False
    frame_count = 0
    seen_track_ids: set[int] = set()
    started_at = time.perf_counter()

    try:
        yolo_model = YOLO(str(yolo_weights))
        tracker_file = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".yaml",
            prefix="cctv_tracker_",
            delete=False,
            encoding="utf-8",
        )
        tracker_path = tracker_file.name
        with tracker_file:
            tracker_file.write(
                "tracker_type: bytetrack\n"
                f"track_high_thresh: {confidence_threshold}\n"
                "track_low_thresh: 0.02\n"
                f"new_track_thresh: {confidence_threshold}\n"
                "match_thresh: 0.9\n"
                f"track_buffer: {track_buffer}\n"
                "fuse_score: True\n"
            )

        if needs_pose:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            detector_options = vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(pose_model_path)),
                num_poses=1,
            )
            detector = vision.PoseLandmarker.create_from_options(detector_options)

        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise ValueError(f"OpenCV could not open the uploaded video: {input_path.name}")

        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        fps = source_fps if np.isfinite(source_fps) and source_fps > 0 else 25.0
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if frame_w <= 0 or frame_h <= 0:
            raise ValueError("The uploaded video has invalid frame dimensions.")

        radar_size = 400
        homography = get_homography_matrix(frame_w, frame_h, radar_size)
        output_size = (frame_w + radar_size, max(frame_h, radar_size))
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            output_size,
        )
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not initialize the output video writer.")

        track_history: defaultdict[int, list[list[float]]] = defaultdict(list)
        track_states: defaultdict[int, str] = defaultdict(lambda: "INITIALIZING")

        while True:
            ret, frame = capture.read()
            if not ret:
                break
            frame_count += 1

            radar_canvas = np.zeros((radar_size, radar_size, 3), dtype=np.uint8)
            for grid in range(100, radar_size, 100):
                cv2.line(radar_canvas, (grid, 40), (grid, radar_size), (35, 44, 58), 1)
                cv2.line(radar_canvas, (0, grid), (radar_size, grid), (35, 44, 58), 1)
            cv2.putText(
                radar_canvas,
                "TOP-DOWN RADAR",
                (12, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (235, 242, 255),
                2,
            )

            results = yolo_model.track(
                frame,
                persist=True,
                classes=[0],
                conf=confidence_threshold,
                imgsz=640,
                tracker=tracker_path,
                verbose=False,
            )
            frame_points: dict[int, tuple[int, int]] = {}
            frame_colors: dict[int, tuple[int, int, int]] = {}

            boxes_result = results[0].boxes
            if boxes_result.id is not None:
                boxes = boxes_result.xywh.cpu().numpy()
                track_ids = boxes_result.id.cpu().numpy().astype(int)

                for box, track_id in zip(boxes, track_ids):
                    track_id = int(track_id)
                    seen_track_ids.add(track_id)
                    history = track_history[track_id]
                    history.append(box.tolist())
                    if len(history) > 25:
                        history.pop(0)

                    x_center, y_center, width, height = box
                    x1 = int(x_center - width / 2)
                    y1 = int(y_center - height / 2)
                    x2 = int(x_center + width / 2)
                    y2 = int(y_center + height / 2)

                    if len(history) == 25:
                        normalized_distance, stationary_ratio = compute_live_spatial_features(history[::5])
                        left_angle = right_angle = pose_confidence = 0.0

                        if needs_pose and height >= 43 and x2 > x1 and y2 > y1:
                            pad_x, pad_y = int(width * 0.1), int(height * 0.1)
                            crop_x1 = max(0, x1 - pad_x)
                            crop_y1 = max(0, y1 - pad_y)
                            crop_x2 = min(frame.shape[1], x2 + pad_x)
                            crop_y2 = min(frame.shape[0], y2 + pad_y)

                            if crop_x2 > crop_x1 and crop_y2 > crop_y1:
                                crop = cv2.cvtColor(
                                    frame[crop_y1:crop_y2, crop_x1:crop_x2],
                                    cv2.COLOR_BGR2RGB,
                                )
                                if crop.size:
                                    pose_result = detector.detect(
                                        mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
                                    )
                                    if pose_result.pose_landmarks:
                                        landmarks = pose_result.pose_landmarks[0]
                                        pose_confidence = float(
                                            getattr(landmarks[15], "visibility", 1.0)
                                        )
                                        if pose_confidence > 0.4:
                                            left_shoulder = np.array([landmarks[11].x, landmarks[11].y])
                                            left_elbow = np.array([landmarks[13].x, landmarks[13].y])
                                            left_wrist = np.array([landmarks[15].x, landmarks[15].y])
                                            right_shoulder = np.array([landmarks[12].x, landmarks[12].y])
                                            right_elbow = np.array([landmarks[14].x, landmarks[14].y])
                                            right_wrist = np.array([landmarks[16].x, landmarks[16].y])
                                            left_angle = calculate_joint_angle(
                                                left_shoulder, left_elbow, left_wrist
                                            )
                                            right_angle = calculate_joint_angle(
                                                right_shoulder, right_elbow, right_wrist
                                            )
                                        else:
                                            pose_confidence = 0.0

                        feature_values = {
                            "normalized_distance": normalized_distance,
                            "stationary_ratio": stationary_ratio,
                            "left_elbow_angle": left_angle,
                            "right_elbow_angle": right_angle,
                            "pose_confidence": pose_confidence,
                        }
                        feature_vector = build_feature_vector(feature_values, feature_columns)
                        track_states[track_id] = str(activity_model.predict(feature_vector)[0])

                    state = track_states[track_id]
                    color = (
                        (0, 220, 130)
                        if state == "ACTIVE"
                        else (40, 100, 255)
                        if state == "IDLE"
                        else (160, 160, 160)
                    )
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame,
                        f"ID:{track_id}  {state}",
                        (x1, max(18, y1 - 9)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )

                    radar_x, radar_y = get_bev_point(x_center, y2, homography)
                    frame_points[track_id] = (
                        int(np.clip(radar_x, 0, radar_size - 1)),
                        int(np.clip(radar_y, 0, radar_size - 1)),
                    )
                    frame_colors[track_id] = color

            interaction_radius = 50
            track_ids = list(frame_points)
            for index, first_id in enumerate(track_ids):
                first_point = frame_points[first_id]
                for second_id in track_ids[index + 1:]:
                    second_point = frame_points[second_id]
                    dx = first_point[0] - second_point[0]
                    dy = first_point[1] - second_point[1]
                    if dx * dx + dy * dy < interaction_radius * interaction_radius:
                        cv2.line(radar_canvas, first_point, second_point, (0, 210, 255), 2)
                        mid_x = (first_point[0] + second_point[0]) // 2
                        mid_y = (first_point[1] + second_point[1]) // 2
                        cv2.putText(
                            radar_canvas,
                            "GROUP",
                            (mid_x, max(45, mid_y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            (0, 220, 255),
                            1,
                        )

            for track_id, point in frame_points.items():
                cv2.circle(radar_canvas, point, 6, frame_colors[track_id], -1)
                cv2.putText(
                    radar_canvas,
                    str(track_id),
                    (point[0] + 8, point[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                )

            combined_frame = np.zeros(
                (output_size[1], output_size[0], 3),
                dtype=np.uint8,
            )
            combined_frame[:frame_h, :frame_w] = frame
            combined_frame[:radar_size, frame_w:] = radar_canvas
            writer.write(combined_frame)

            if progress_callback and (frame_count % 15 == 0 or frame_count == total_frames):
                progress_callback(frame_count, total_frames)

    except Exception:
        failed = True
        raise
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if detector is not None:
            detector.close()
        if tracker_path is not None:
            try:
                Path(tracker_path).unlink()
            except FileNotFoundError:
                pass
        if failed:
            try:
                output_path.unlink()
            except FileNotFoundError:
                pass

    if frame_count == 0:
        try:
            output_path.unlink()
        except FileNotFoundError:
            pass
        raise ValueError("The uploaded video contains no readable frames.")

    if progress_callback:
        progress_callback(frame_count, max(total_frames, frame_count))

    return ProcessingSummary(
        output_path=output_path,
        frames_processed=frame_count,
        unique_people=len(seen_track_ids),
        fps=fps,
        elapsed_seconds=time.perf_counter() - started_at,
    )
