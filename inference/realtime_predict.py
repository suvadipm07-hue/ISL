"""
realtime_predict.py
Real-time Indian Sign Language recognition using webcam input,
supporting BOTH hands (Updated for MediaPipe Tasks API).
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import joblib
import os
from collections import deque, Counter
from datetime import datetime

MODELS_DIR = "../models"
LOGS_DIR = "../outputs/session_logs"

NUM_LANDMARKS = 21
FEATURES_PER_HAND = NUM_LANDMARKS * 3  # 63
TOTAL_FEATURES = FEATURES_PER_HAND * 2  # 126

# Hand connections for drawing with OpenCV
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),# Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                                # Palm
]


# --------------------------------------------------------------------
# Load trained model artifacts
# --------------------------------------------------------------------
def load_artifacts():
    required = ["isl_mlp_model.pkl", "label_encoder.pkl", "scaler.pkl"]
    for fname in required:
        path = os.path.join(MODELS_DIR, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing '{path}'. Run training/train_model.py first."
            )

    model = joblib.load(os.path.join(MODELS_DIR, "isl_mlp_model.pkl"))
    le = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))

    expected = model.n_features_in_
    if expected != TOTAL_FEATURES:
        print(f"WARNING: Loaded model expects {expected} features, "
              f"but this script builds {TOTAL_FEATURES}-dim vectors "
              f"(two-hand). Retrain with the updated "
              f"extract_landmarks.py if you see shape errors.")

    return model, le, scaler


# --------------------------------------------------------------------
# Landmark normalization
# --------------------------------------------------------------------
def normalize_single_hand(landmarks):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
    wrist = coords[0].copy()
    coords -= wrist

    scale = np.linalg.norm(coords[9])
    if scale > 1e-6:
        coords /= scale

    return coords.flatten()  # 63 values


def landmarks_to_feature_vector(detection_result):
    """
    Build a fixed 126-value feature vector, placing each detected hand
    into its LEFT/RIGHT slot based on MediaPipe's handedness label.
    Missing hands are zero-filled. Returns None if no hand detected.
    """
    left = np.zeros(FEATURES_PER_HAND)
    right = np.zeros(FEATURES_PER_HAND)

    if not detection_result.hand_landmarks:
        return None

    for hand_landmarks, handedness in zip(
        detection_result.hand_landmarks, detection_result.handedness
    ):
        label = handedness[0].category_name  # "Left" or "Right"
        features = normalize_single_hand(hand_landmarks)

        if label == "Left":
            left = features
        else:
            right = features

    return np.concatenate([left, right])  # 126 values


def draw_landmarks_opencv(frame, detection_result):
    """Helper to draw hand landmarks using OpenCV."""
    if not detection_result.hand_landmarks:
        return

    h, w, _ = frame.shape
    for hand_landmarks in detection_result.hand_landmarks:
        for connection in HAND_CONNECTIONS:
            pt1 = hand_landmarks[connection[0]]
            pt2 = hand_landmarks[connection[1]]
            x1, y1 = int(pt1.x * w), int(pt1.y * h)
            x2, y2 = int(pt2.x * w), int(pt2.y * h)
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        for lm in hand_landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)


def main():
    print("Loading model artifacts...")
    model, le, scaler = load_artifacts()

    print("Initializing MediaPipe Hand Landmarker...")
    base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6
    )
    detector = vision.HandLandmarker.create_from_options(options)

    # State machine for stable predictions
    IDLE, CHARGING, COMMITTED = 0, 1, 2
    state = IDLE

    CHARGE_BUFFER_SIZE = 10
    CHARGE_THRESHOLD = 8
    CONFIDENCE_THRESHOLD = 0.7

    charge_buffer = deque(maxlen=CHARGE_BUFFER_SIZE)
    committed_label = None
    output_text = ""
    detection_log = []

    print("Opening webcam...")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Error: Could not open webcam. Check if another app is using it.")
        return

    print("Webcam opened successfully! Starting real-time recognition.")
    print("Press 'q' to quit, 'c' to clear text, 'b' for backspace.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame from webcam.")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        detection_result = detector.detect(mp_image)

        current_pred = None
        confidence = 0.0
        hands_detected = 0

        if detection_result.hand_landmarks:
            hands_detected = len(detection_result.hand_landmarks)
            draw_landmarks_opencv(frame, detection_result)

            features = landmarks_to_feature_vector(detection_result)

            if features is not None and len(features) == model.n_features_in_:
                features_scaled = scaler.transform([features])

                proba = model.predict_proba(features_scaled)[0]
                pred_idx = np.argmax(proba)
                confidence = proba[pred_idx]

                if confidence > CONFIDENCE_THRESHOLD:
                    current_pred = le.inverse_transform([pred_idx])[0]

        # State machine update
        if current_pred is None:
            state = IDLE
            charge_buffer.clear()
            committed_label = None
        else:
            charge_buffer.append(current_pred)

            if state == IDLE:
                state = CHARGING

            if state == CHARGING and len(charge_buffer) == charge_buffer.maxlen:
                most_common, count = Counter(charge_buffer).most_common(1)[0]
                if count >= CHARGE_THRESHOLD and most_common != committed_label:
                    committed_label = most_common
                    output_text += most_common
                    state = COMMITTED

                    timestamp = datetime.now().strftime("%H:%M:%S")
                    print(f"[{timestamp}] Detected: {most_common}  "
                          f"(confidence {confidence:.2f})  "
                          f"Text so far: {output_text}")
                    detection_log.append((timestamp, most_common, confidence))

            if state == COMMITTED and current_pred != committed_label:
                state = CHARGING
                charge_buffer.clear()
                charge_buffer.append(current_pred)

        # Display overlay
        h, w = frame.shape[:2]

        cv2.rectangle(frame, (0, 0), (w, 60), (30, 30, 30), -1)
        display_pred = current_pred if current_pred else "-"
        cv2.putText(
            frame,
            f"Sign: {display_pred}  ({confidence:.2f})  "
            f"Hands: {hands_detected}",
            (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2
        )

        cv2.rectangle(frame, (0, h - 60), (w, h), (50, 50, 50), -1)
        cv2.putText(
            frame, f"Text: {output_text[-30:]}",
            (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
        )

        cv2.imshow("ISL Recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            output_text = ""
            timestamp = datetime.now().strftime("%H:%M:%S")
            print(f"[{timestamp}] --- Text cleared ---")
            detection_log.append((timestamp, "[CLEAR]", None))
        elif key == ord('b'):
            output_text = output_text[:-1]
            timestamp = datetime.now().strftime("%H:%M:%S")
            print(f"[{timestamp}] --- Backspace --- Text now: {output_text}")
            detection_log.append((timestamp, "[BACKSPACE]", None))

    cap.release()
    cv2.destroyAllWindows()

    # Session summary
    print("\n" + "=" * 50)
    print("SESSION SUMMARY")
    print("=" * 50)
    print(f"Final text: {output_text}")
    print(f"Total signs detected: "
          f"{sum(1 for _, l, _ in detection_log if l not in ('[CLEAR]', '[BACKSPACE]'))}")
    
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_filename = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    log_path = os.path.join(LOGS_DIR, log_filename)

    with open(log_path, "w") as f:
        f.write("ISL Recognition Session Log\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Final text: {output_text}\n\n")
        f.write("Detection log:\n")
        for timestamp, label, conf in detection_log:
            if conf is not None:
                f.write(f"[{timestamp}] {label}  (confidence {conf:.2f})\n")
            else:
                f.write(f"[{timestamp}] {label}\n")

    print(f"\nSession log saved to: {log_path}")
    print("=" * 50)


if __name__ == "__main__":
    main()