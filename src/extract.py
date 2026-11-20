
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import cv2
import numpy as np
from pathlib import Path

# Features caracteristics explain in: https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker#task_output
# For design we decide to try just using the "Normalized Results"
SELECTED_FEATURES = {
    "left_hand_landmarks": 21,
    "right_hand_landmarks": 21,
    "pose_landmarks": 33,
    # "face_landmarks": 478,
}

MODEL_PATH = r"D:\Dev\MNA\lsm-hand-tracker\models\holistic_landmarker.task"
VIDEO_PATH = r"D:\Dev\MNA\lsm-hand-tracker\data\raw\WIN_20261119_14_24_09_Pro.mp4"

def prepare_video_frames(video_path: str):
    cap = cv2.VideoCapture(video_path)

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

        if landmarks:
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

# MediaPipe Configuration
BaseOptions = mp.tasks.BaseOptions
HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HolisticLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    min_face_detection_confidence=0.5,
    min_pose_detection_confidence=0.5,
)

# Prepare video frames
decoded_video_frames = prepare_video_frames(VIDEO_PATH)

# Store the results of each inference
video_features = []
video_masks = []
video_timestamps = []

# Create Model and process video
with HolisticLandmarker.create_from_options(options) as landmarker:
    # Synchronous: processes every frame in order with monotic timestamps (no frame drops)
    for mp_image, timestamp_ms in decoded_video_frames:
        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        features, mask = extract_features(result, SELECTED_FEATURES)

        # Store the results of the current frame.
        video_features.append(features)
        video_masks.append(mask)
        video_timestamps.append(timestamp_ms)
        print(
            f"Timestamp: {timestamp_ms:>6} ms | "
            f"Shape: ({len(features)}, {len(features[0])}) | "
            f"Detected: {sum(mask)}/{len(mask)} | "
            f"Left: {len(result.left_hand_landmarks)} | "
            f"Right: {len(result.right_hand_landmarks)} | "
            f"Pose: {len(result.pose_landmarks)}"
        )


video_features = np.asarray(video_features, dtype=np.float32)
video_masks = np.asarray(video_masks, dtype=bool)
video_timestamps = np.asarray(video_timestamps, dtype=np.int64)

print("\nVideo processing completed:")
print(f"Features shape:   {video_features.shape}")
print(f"Masks shape:      {video_masks.shape}")
print(f"Timestamps shape: {video_timestamps.shape}")


output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / f"{Path(VIDEO_PATH).stem}.npz"

np.savez_compressed(
    output_path,
    landmarks=video_features,
    mask=video_masks,
    timestamps=video_timestamps,
    feature_groups=np.array(list(SELECTED_FEATURES.keys())),
)

print(f"Saved video features to: {output_path}")