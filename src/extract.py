import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import cv2
import numpy as np
from pathlib import Path
import csv
import os

from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter

# Global Variables
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFEST_PATH = DATA_DIR / "manifest.csv"
MODEL_PATH = PROJECT_DIR / "models" / "holistic_landmarker.task"

# Features characteristics explained in:
# https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker#task_output
# For design we decide to try just using the "Normalized Results".
SELECTED_FEATURES = {
    "left_hand_landmarks": 21,
    "right_hand_landmarks": 21,
    "pose_landmarks": 33,
    # "face_landmarks": 478,
}

MANIFEST_COLUMNS = [
        "video_id",
        "label",
        "source_path",
        "processed_path",
        "model_name",
        "schema_version",
        "frames",
        "left_hand_detected_frames",
        "right_hand_detected_frames",
        "pose_detected_frames",
        "both_hands_detected_frames",
        "any_hand_detected_frames",
        "status",
        "error",
    ]

SCHEMA_VERSION = 1
OVERWRITE_EXISTING = True
PRINT_EVERY_FRAME = False
MAX_WORKERS = max(1, (os.cpu_count() or 1) // 2)

def inference_model_setup():
    BaseOptions = python.BaseOptions
    HolisticLandmarker = vision.HolisticLandmarker
    HolisticLandmarkerOptions = vision.HolisticLandmarkerOptions
    VisionRunningMode = vision.RunningMode

    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=VisionRunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_pose_detection_confidence=0.5,
    )

    landmarker = HolisticLandmarker.create_from_options(options)

    return landmarker

def get_video_label(video_path: Path) -> str:
    relative_path = video_path.relative_to(RAW_DIR)
    if len(relative_path.parts) < 2:
        raise ValueError(f"Video must be inside a class folder: {video_path}")
    return video_path.parent.name
    
def prepare_video_frames(video_path: Path):
    """Return: mp_image and timestamps_ms for the whole frames that are in the video"""
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_index = 0
        while cap.isOpened():
            ok, bgr_frame = cap.read()
            if not ok:
                break
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = round((frame_index * 1000.0) / fps)
            frame_index += 1
            yield mp_image, timestamp_ms
    finally:
        cap.release()

def extract_features(result, selected_features: dict[str, int]):
    """
    Extract and structure normalized landmarks from a MediaPipe Holistic result.

    Each landmark is represented by five values:
        [x, y, z, visibility, presence]

    The selected_features dictionary defines which landmark groups to extract,
    their expected number of landmarks, and their order in the output.

    MediaPipe Holistic provides:
        - left_hand_landmarks:  21 landmarks
        - right_hand_landmarks: 21 landmarks
        - pose_landmarks:       33 landmarks
        - face_landmarks:      478 landmarks

    If MediaPipe does not detect a selected group, its expected rows are
    filled with zeros to maintain consistent output dimensions.

    Missing visibility or presence values are also replaced with zero.

    A boolean mask indicates whether each landmark was returned by MediaPipe:
        True  = Landmark detected.
        False = Landmark missing; row filled with zeros.

    Output shape:
        N is the sum of the selected landmark counts.
        For example, selecting both hands and pose gives N = 75.

    Args:
        result: HolisticLandmarkerResult returned by MediaPipe.
        selected_features: Dictionary mapping landmark group names to
            their expected number of landmarks.

    Returns:
        features: List of shape (N, 5), containing landmark values.
        mask: List of shape (N,), indicating detected landmarks.

    Reference:
        https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker#task_output
    """

    features = []
    mask = []

    for feature, expected_count in selected_features.items():
        # Get the landmarks returned by MediaPipe for this group.
        landmarks = getattr(result, feature)

        if landmarks and len(landmarks) == expected_count:
            # MediaPipe detected this group.
            for landmark in landmarks:
                x = landmark.x
                y = landmark.y
                z = landmark.z

                visibility = landmark.visibility
                presence = landmark.presence

                # Replace missing optional values with zero.
                if visibility is None:
                    visibility = 0.0

                if presence is None:
                    presence = 0.0

                # Add one row containing five values.
                features.append([x, y, z, visibility, presence])

                # This landmark was returned by MediaPipe.
                mask.append(True)

        else:
            # MediaPipe did not detect this group.
            # Add the expected number of empty rows.
            for _ in range(expected_count):
                features.append([0.0, 0.0, 0.0, 0.0, 0.0])

                # This row contains imputed values.
                mask.append(False)

    return features, mask

def video_inference(video_path: Path):
    
    # Store the results of each inference
    video_features = []
    video_masks = []
    video_timestamps = []

    # Create the generator that holds the frames and timestamps to be itereded
    decoded_video_frames = prepare_video_frames(video_path)

    # Create the inference model uisng with for context control
    with inference_model_setup() as landmarker:
        for mp_image, timestamp_ms in decoded_video_frames:
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            features, mask = extract_features(result, SELECTED_FEATURES)

            # Store the results of the current frame
            video_features.append(features)
            video_masks.append(mask)
            video_timestamps.append(timestamp_ms)

            if PRINT_EVERY_FRAME:
                print(
                    f"Timestamp: {timestamp_ms:>6} ms | "
                    f"Shape: ({len(features)}, {len(features[0])}) | "
                    f"Detected: {sum(mask)}/{len(mask)} | "
                    f"Left: {len(result.left_hand_landmarks)} | "
                    f"Right: {len(result.right_hand_landmarks)} | "
                    f"Pose: {len(result.pose_landmarks)}"
                )

    if not video_features:
        raise ValueError(f"Video contains no readable frames: {video_path}")

    landmarks_array = np.asarray(video_features, dtype=np.float32)
    masks_array = np.asarray(video_masks, dtype=bool)
    timestamps_array = np.asarray(video_timestamps, dtype=np.int64)

    print(f"  Features: {landmarks_array.shape}")
    print(f"  Masks: {masks_array.shape}")
    print(f"  Timestamps: {timestamps_array.shape}")

    return landmarks_array, masks_array, timestamps_array

def save_video_features(output_path: Path, landmarks_array: np.ndarray, mask_array: np.ndarray, timestamps_array: np.ndarray):
    # Create the output directory and any missing parent directories
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save to a temporary file first to avoid leaving an incomplete NPZ on error.
    temporary_path = output_path.with_name(output_path.stem + ".tmp.npz")

    try:
        np.savez_compressed(
            temporary_path,
            landmarks=landmarks_array,
            mask=mask_array,
            timestamps=timestamps_array,
            feature_groups=np.asarray(list(SELECTED_FEATURES.keys())),
            feature_counts=np.asarray(list(SELECTED_FEATURES.values())),
            schema_version=np.asarray(SCHEMA_VERSION, dtype=np.int32),
            model_name=np.asarray(MODEL_PATH.name),
        )
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

def calculate_detection_statistics(masks: np.ndarray) -> dict:
    detected_groups = {}
    start = 0

    for feature, count in SELECTED_FEATURES.items():
        end = start + count
        detected_groups[feature] = np.all(masks[:, start:end], axis=1)
        start = end

    left_hand = detected_groups["left_hand_landmarks"]
    right_hand = detected_groups["right_hand_landmarks"]
    pose = detected_groups["pose_landmarks"]

    return {
        "left_hand_detected_frames": int(np.sum(left_hand)),
        "right_hand_detected_frames": int(np.sum(right_hand)),
        "pose_detected_frames": int(np.sum(pose)),
        "both_hands_detected_frames": int(np.sum(left_hand & right_hand)),
        "any_hand_detected_frames": int(np.sum(left_hand | right_hand)),
    }

def process_video_record(video_path: Path) -> dict:
    relative_path = video_path.relative_to(RAW_DIR)
    output_path = PROCESSED_DIR / relative_path.with_suffix(".npz")

    record = {
        "video_id": relative_path.with_suffix("").as_posix(),
        "label": "",
        "source_path": video_path.relative_to(DATA_DIR).as_posix(),
        "processed_path": output_path.relative_to(DATA_DIR).as_posix(),
        "frames": 0,
        "status": "",
        "error": "",
    }

    try:
        record["label"] = get_video_label(video_path)

        if output_path.exists() and not OVERWRITE_EXISTING:
            with np.load(output_path) as saved_data:
                masks = saved_data["mask"]
                timestamps = saved_data["timestamps"]

                record["model_name"] = saved_data["model_name"].item()
                record["schema_version"] = saved_data["schema_version"].item()

            record["status"] = "skipped"

        else:
            landmarks, masks, timestamps = video_inference(video_path)

            save_video_features(
                output_path,
                landmarks,
                masks,
                timestamps,
            )

            record["model_name"] = MODEL_PATH.name
            record["schema_version"] = SCHEMA_VERSION
            record["status"] = "success"

        # Collect metadata for the manifest
        record["frames"] = len(timestamps)

        # Calculate detection statistics
        statistics = calculate_detection_statistics(masks)
        record.update(statistics)

    except Exception as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"

    return record

def process_dataset():
    start_time = perf_counter()
    videos = sorted(RAW_DIR.rglob("*.mp4"))
    counts = {
        "success": 0,
        "skipped": 0,
        "error": 0,
    }

    if not videos:
        raise FileNotFoundError(f"No MP4 videos found in: {RAW_DIR}")

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Rewrite the manifest on each run, including previously processed videos.
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()

        # Create a pool of worker threads.
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:

            futures = []

            # Submit all tasks without waiting for their results.
            for video_path in videos:
                future = executor.submit(process_video_record, video_path)
                futures.append(future)

            # Collect tasks in completion order.
            # If no result is available, as_completed() blocks the main thread
            # until a worker signals completion through a synchronization event.
            # Workers continue processing independently without busy waiting.
            for index, future in enumerate(as_completed(futures), start=1):
                record = future.result()
                counts[record["status"]] += 1

                # Write results exclusively from the main thread.
                writer.writerow(record)
                manifest_file.flush()

                print(f"[{index}/{len(videos)}] {record['video_id']}")
                print(f"  Status: {record['status']}")
                print(f"  Frames: {record['frames']}")

                if record["status"] == "error":
                    print(f"  Error: {record['error']}")

    # Calculate overall pipeline performance.
    elapsed_time = perf_counter() - start_time
    videos_per_second = len(videos) / elapsed_time

    print("\nPipeline summary:")
    print(f"  Workers: {MAX_WORKERS}")
    print(f"  Total videos: {len(videos)}")
    print(f"  Successful: {counts['success']}")
    print(f"  Skipped: {counts['skipped']}")
    print(f"  Failed: {counts['error']}")
    print(f"  Execution time: {elapsed_time:.2f} seconds")
    print(f"  Execution time: {elapsed_time / 60:.2f} minutes")
    print(f"  Throughput: {videos_per_second:.2f} videos/second")
    print(f"  Manifest saved: {MANIFEST_PATH}")

def main():
    process_dataset()

if __name__ == "__main__":
    main()
