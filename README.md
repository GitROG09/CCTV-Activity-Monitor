# Spatial-Aware CCTV Activity Monitor

> **vConstruct Internship — Onboarding Training Project**
>
> This repository is a hands-on onboarding exercise in computer vision, temporal
> feature engineering, activity classification, perspective mapping, and building
> a local interactive dashboard.

The application analyzes a **recorded CCTV video**. It detects and tracks people,
classifies their motion as `ACTIVE` or `IDLE`, maps their approximate ground
positions onto a top-down radar, and marks nearby tracked people as a group.
The NiceGUI dashboard previews and downloads the annotated result.

## What the application does

1. Accepts an MP4, MPG, or MPEG video in the local NiceGUI dashboard.
2. Uses YOLOv8 and ByteTrack to detect people and assign per-video track IDs.
3. Builds movement features from a rolling history for each ID. Pose features are
   added when the saved activity model expects them and a person is large enough
   for pose estimation.
4. Predicts `ACTIVE` or `IDLE` with the saved Random Forest model.
5. Projects the bottom-center of each person box onto a radar canvas and draws
   proximity edges between nearby points.
6. Combines the camera frame and radar into a downloadable MP4.

This is a **video-file analysis demo**, not a live CCTV stream, physical distance
measurement system, or safety-critical alerting product.

## Runtime architecture

```mermaid
flowchart LR
    U[Intern / analyst] -->|Upload MP4 / MPG| UI[NiceGUI dashboard]
    UI -->|Run in background worker| VP[Video processor]
    VP --> YOLO[YOLOv8s person detection]
    YOLO --> BT[ByteTrack IDs]
    BT --> HIST[Rolling history: 25 detections per ID]
    HIST --> MOTION[EMA-smoothed, size-normalized motion]
    HIST --> POSE{Pose features required?}
    POSE -->|Yes, box at least 43 px high| MP[MediaPipe elbow angles and visibility]
    POSE -->|No / pose unavailable| ZERO[Zero-valued pose features]
    MOTION --> FV[Feature row in saved model's feature order]
    MP --> FV
    ZERO --> FV
    FV --> RF[Random Forest: ACTIVE / IDLE]
    BT --> BOX[Annotated camera frame]
    BT --> H[Perspective homography]
    H --> RADAR[Top-down radar points]
    RADAR --> GRAPH[Proximity edges under 50 radar pixels]
    RF --> BOX
    BOX --> COMBINE[Camera + radar side by side]
    GRAPH --> COMBINE
    COMBINE --> OUT[MP4 preview and download]
    OUT --> UI
```

### Per-person inference, step by step

```mermaid
sequenceDiagram
    participant F as Video frame
    participant Y as YOLOv8 + ByteTrack
    participant H as Track history
    participant P as MediaPipe
    participant M as Random Forest
    participant R as Radar/output writer

    F->>Y: Detect person boxes and update IDs
    Y->>H: Append xywh box to that ID's history
    Note over H: Keep the latest 25 detections
    H->>H: Sample every fifth box and calculate smoothed motion
    opt Model includes pose features and box height >= 43 px
        F->>P: Estimate pose inside padded person crop
        P-->>M: Elbow angles and wrist visibility
    end
    H->>M: Movement features (plus pose values or zeroes)
    M-->>R: ACTIVE / IDLE prediction
    Y->>R: Draw box and track ID
    R->>R: Homography point, proximity edges, and combined frame
```

## Activity features and model

The active model artifact is `models/activity_rf_model.pkl`. The dashboard reads
its feature list from the artifact and uses that order when preparing each model
input.

| Feature | Meaning |
| --- | --- |
| `normalized_distance` | Total EMA-smoothed center movement across sampled boxes, divided by mean box height. |
| `stationary_ratio` | Fraction of sampled intervals whose size-normalized movement is below `0.05`. |
| `left_elbow_angle` | MediaPipe shoulder–elbow–wrist angle for the left arm. |
| `right_elbow_angle` | Equivalent angle for the right arm. |
| `pose_confidence` | Visibility of the left wrist landmark; zero when pose is unavailable or visibility is too low. |

The checked-in model uses all five features. The processor also accepts the
two-feature schema produced by the older CAVIAR-only trainer, and skips MediaPipe
when the selected model does not use pose features.

### Warm-up and pose fallback

- Each track must accumulate 25 detections before classification starts. Until
  then its label is `INITIALIZING`.
- For motion features, the processor samples the history at five-detection
  intervals and applies an EMA to the center coordinates to reduce detector
  jitter.
- Pose estimation is skipped for boxes shorter than 43 pixels. If the left wrist
  visibility is at or below `0.4`, pose features remain zero.
- Labels are inferred from the current rolling window and may change as the
  person moves.

### Training and evaluation notes

The current five-feature training route is:

```mermaid
flowchart LR
    C[CAVIAR XML] --> CP[CAVIAR parser]
    V[VIRAT object annotations] --> VP[VIRAT parser]
    CP --> A[Unified person/frame annotations]
    VP --> A
    A --> PE[Optional MediaPipe pose extraction]
    PE --> MERGE[Merge pose values by dataset, video, person, and frame]
    A --> MERGE
    MERGE --> WIN[Downsample and build five-sample windows]
    WIN --> LABEL[Assign ACTIVE / IDLE labels]
    LABEL --> DATA[multi_dataset_features.pkl]
    DATA --> TRAIN[Train Random Forest]
    TRAIN --> MODEL[models/activity_rf_model.pkl]
```

Relevant scripts:

1. `src/features/pose_extraction.py` extracts frame-level pose features.
2. `src/features/multi_dataset_extractor.py` parses annotations, optionally
   merges pose data, builds windows, and saves the five-feature dataset.
3. `src/models/train_multi_model.py` trains the five-feature Random Forest and
   reports a stratified random train/test split.

The VIRAT parser labels person rows as moving; the multi-dataset extractor
assigns VIRAT window labels using a normalized-distance threshold. CAVIAR labels
are derived from its situation/movement annotations. The training split in
`train_multi_model.py` is **not sequence-held-out**; it should not be interpreted
as proof of cross-camera generalization. `src/evaluation/loso_evaluation.py`
contains a separate leave-one-video-out helper for an eight-sequence dataset.

There is also an older, separate CAVIAR-only route:
`src/data/generate_dataset.py` builds longer windows and
`src/classification/train_final_model.py` trains a two-feature model. That
trainer writes to the same model artifact path, so running it replaces the
five-feature model. The current processor can read either supported schema.
`src/detection/run_prototype.py` is an earlier trajectory-only video prototype;
it is not the NiceGUI application entry point.

Raw datasets and generated training files are not included in this repository.
They are ignored by Git, so the training steps require locally supplied CAVIAR
and VIRAT data. The dashboard can use the included model and inference assets
without those training datasets.

## Repository map

| Path | Role |
| --- | --- |
| `app.py` | NiceGUI page, upload/settings controls, progress state, result preview and download. |
| `src/detection/video_processor.py` | Video inference, tracking, feature creation, prediction, radar rendering, and output writing. |
| `src/data/caviar_parser.py` | Reads CAVIAR XML annotations. |
| `src/data/virat_parser.py` | Reads VIRAT person-object annotations. |
| `src/features/pose_extraction.py` | Extracts pose features from annotated person crops. |
| `src/features/multi_dataset_extractor.py` | Builds the five-feature training dataset from CAVIAR and VIRAT. |
| `src/features/motion_features.py` | Motion feature set for the older CAVIAR-only workflow. |
| `src/features/temporal_pose_features.py` | Separate pose-window experiment; it expects pose-coordinate CSV inputs. |
| `src/models/train_multi_model.py` | Trains the current five-feature model. |
| `src/classification/` | Older model training, baseline, and ablation experiments. |
| `src/evaluation/loso_evaluation.py` | Sequence-level split helper for the older LOSO experiment. |
| `calibrate_radar.py` | Interactive four-point calibration helper. |
| `models/activity_rf_model.pkl` | Serialized activity model and feature names. |
| `yolov8s.pt` | YOLO weights used by the dashboard. |
| `pose_landmarker_full.task` | MediaPipe pose model used when pose features are required. |
| `outputs/videos/` | Generated annotated videos; ignored by Git. |

`yolov8n.pt` is present in the repository but is not selected by the current
dashboard, which loads `yolov8s.pt`.

## Run the dashboard

### Windows

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:8080`. The app binds to localhost by default. To choose
another port, set `PORT` before launching (for example,
`$env:PORT=8081` in PowerShell or `PORT=8081` in a POSIX shell).

### Dashboard controls

| Control | Effect |
| --- | --- |
| Video upload | Accepts `.mp4`, `.mpg`, or `.mpeg` files up to 2 GB. |
| Detection confidence | Sets the YOLO confidence and ByteTrack high/new-track thresholds. |
| Tracker memory | Sets how long ByteTrack may retain a track through missed detections. |
| Start video analysis | Runs inference in a background worker so the UI can continue updating progress. |
| Download MP4 | Downloads the combined annotated camera/radar output. |

Uploaded video is copied to a local temporary file. Generated videos are written
under `outputs/videos/`; remove them when they are no longer needed, especially
if the source footage is sensitive.


## Implementation boundaries and responsible use

### What the activity label means

The model predicts a binary `ACTIVE` or `IDLE` label from a short rolling
track window. It does not recognize named actions such as theft, fighting,
falling, loitering, or other intent-based events. A label is a model output,
not proof of a person's behaviour or intent. Track IDs are temporary
within-video tracker identifiers; they are not identities and are not linked
across separate videos.

The live feature row is assembled in the exact feature order stored with the
model. Movement is smoothed with an exponential moving average and normalized
by bounding-box height. If pose features are required, MediaPipe estimates
elbow angles from a person crop. Pose inference is skipped for small boxes;
unavailable or low-visibility pose values fall back to zero. The current
`pose_confidence` value is based on left-wrist visibility, so it should not
be interpreted as a general confidence score for the full pose.

### Radar and proximity interpretation

The radar uses a perspective homography from a generic trapezoid in the camera
frame to a 400×400 canvas. The projected point is the bottom-centre of each
person's bounding box. Unless the source points are calibrated for the camera,
the radar is a visualization of approximate image-plane position, not a
surveyed floor plan. The `GROUP` marker is drawn when two projected points are
within 50 radar pixels; it is a proximity heuristic, not evidence of a social
group, interaction, or real-world distance.

### Data, privacy, and deployment

- The dashboard processes uploaded recorded video locally and writes annotated
  output files under `outputs/videos/`. The output directory is served by the
  local NiceGUI app for preview and download; generated videos remain on disk
  until removed. The app does not provide retention scheduling or automatic
  cleanup of completed outputs.
- The application has no user authentication, role-based access, audit trail,
  encryption-at-rest workflow, or production access controls. Keep it bound to
  localhost and use only footage you are authorized to process.
- Person detection and tracking are not identity recognition. Nevertheless,
  uploaded CCTV footage and generated clips can contain personal information;
  handle, retain, and share them under the applicable consent, policy, and
  legal requirements.
- The model and inference weights are executable/third-party artifacts.
  Use trusted repository files and review upstream model/library terms before
  redistributing or deploying them.

### Training caveats

The current multi-dataset trainer uses a stratified random window split.
Windows from the same video can therefore appear in both train and test sets,
so its printed report is not a sequence-independent estimate. The separate
LOSO helper enforces held-out video separation for exactly eight sequences,
but it is not automatically run by the current dashboard trainer. VIRAT
training labels are derived from a normalized-distance threshold, while
CAVIAR labels are mapped from dataset annotations; these label sources are
not identical and can introduce dataset-specific bias. Do not present the
random-split score as evidence of generalization to arbitrary CCTV cameras.


## Radar calibration and interpretation

By default, `get_homography_matrix()` in
`src/detection/video_processor.py` maps a trapezoid from the camera frame onto a
400×400 square. This is a generic perspective transform, not a calibrated
physical floor plan.

To customize it:

1. Set the sample video path in `calibrate_radar.py` to a local video.
2. Run `python calibrate_radar.py`.
3. Click the ground-plane corners in this order: top-left, top-right,
   bottom-right, bottom-left.
4. Replace `source_points` in `get_homography_matrix()` with the printed points.

The `GROUP` edge threshold is 50 radar pixels. Unless the camera is calibrated
and the threshold is tuned for its scene, it represents visual proximity on the
radar—not meters or a real-world distance.

## Onboarding learning path

1. **Run it:** upload a short clip and inspect IDs, labels, progress, and output.
2. **Trace one track:** follow a bounding box from YOLO/ByteTrack into the
   rolling history and model feature row.
3. **Explore features:** compare movement-only values with pose values and
   understand the zero fallback for small or low-confidence poses.
4. **Inspect the radar:** trace the bottom-center point through the homography
   and see how changing the calibration affects the map.
5. **Study training:** follow the parser → window → label → model path, then
   compare the random split with sequence-level evaluation.

## Technology

- **Dashboard:** NiceGUI
- **Detection and tracking:** Ultralytics YOLOv8 and ByteTrack
- **Pose estimation:** MediaPipe Pose
- **Video and perspective mapping:** OpenCV
- **Classification and serialization:** scikit-learn and joblib
- **Feature/data handling:** NumPy and pandas
