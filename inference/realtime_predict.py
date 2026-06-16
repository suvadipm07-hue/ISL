"""
realtime_predict.py
Real-time Indian Sign Language recognition using webcam input,
supporting BOTH hands.

Feature vector layout (126 values total) — must match extract_landmarks.py:
  [0:63]   -> Left hand  (21 landmarks x 3) — zeros if not detected
  [63:126] -> Right hand (21 landmarks x 3) — zeros if not detected

Uses a three-state machine (IDLE -> CHARGING -> COMMITTED) to avoid
"sign spam" -- a sign must be held steadily for several frames
before it is committed to the output text.

LOGGING:
- Every time a sign is committed (held steadily), it's printed to the
  terminal immediately with a timestamp, e.g.:
      [14:32:07] Detected: A  (confidence 0.97)  Text so far: A
- When you quit ('q'), the full session is printed as a summary and
  saved to a timestamped .txt file in '../outputs/session_logs/'.

Controls:
    q - quit
    c - clear output text
    b - backspace (remove last character)

Run from inside the 'inference' folder:
    python realtime_predict.py
"""

import cv2
import mediapipe as mp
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
# Landmark normalization (same as extract_landmarks.py)
# --------------------------------------------------------------------
def normalize_single_hand(landmarks):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
    wrist = coords[0].copy()
    coords -= wrist

    scale = np.linalg.norm(coords[9])
    if scale > 1e-6:
        coords /= scale

    return coords.flatten()  # 63 values


def landmarks_to_feature_vector(result):
    """
    Build a fixed 126-value feature vector, placing each detected hand
    into its LEFT/RIGHT slot based on MediaPipe's handedness label.
    Missing hands are zero-filled. Returns None if no hand detected.
    """
    left = np.zeros(FEATURES_PER_HAND)
    right = np.zeros(FEATURES_PER_HAND)

    if not result.multi_hand_landmarks:
        return None

    for hand_landmarks, handedness in zip(
        result.multi_hand_landmarks, result.multi_handedness
    ):
        label = handedness.classification[0].label  # "Left" or "Right"
        features = normalize_single_hand(hand_landmarks.landmark)

        if label == "Left":
            left = features
        else:
            right = features

    return np.concatenate([left, right])  # 126 values


def main():
    model, le, scaler = load_artifacts()

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    # ----------------------------------------------------------------
    # State machine for stable predictions
    # ----------------------------------------------------------------
    IDLE, CHARGING, COMMITTED = 0, 1, 2
    state = IDLE

    CHARGE_BUFFER_SIZE = 10   # number of recent frames to track
    CHARGE_THRESHOLD = 8      # how many of those frames must agree
    CONFIDENCE_THRESHOLD = 0.7

    charge_buffer = deque(maxlen=CHARGE_BUFFER_SIZE)
    committed_label = None
    output_text = ""

    # Log of every committed sign: list of (timestamp, label, confidence)
    detection_log = []

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    print("Starting real-time recognition (both hands supported).")
    print("Press 'q' to quit, 'c' to clear text, 'b' for backspace.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        current_pred = None
        confidence = 0.0
        hands_detected = 0

        if result.multi_hand_landmarks:
            hands_detected = len(result.multi_hand_landmarks)

            # Draw all detected hands
            for hand_landmarks in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

            features = landmarks_to_feature_vector(result)

            if features is not None and len(features) == model.n_features_in_:
                features_scaled = scaler.transform([features])

                proba = model.predict_proba(features_scaled)[0]
                pred_idx = np.argmax(proba)
                confidence = proba[pred_idx]

                if confidence > CONFIDENCE_THRESHOLD:
                    current_pred = le.inverse_transform([pred_idx])[0]

        # ------------------------------------------------------------
        # State machine update
        # ------------------------------------------------------------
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

                    # Print to terminal immediately + record in log
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    print(f"[{timestamp}] Detected: {most_common}  "
                          f"(confidence {confidence:.2f})  "
                          f"Text so far: {output_text}")
                    detection_log.append((timestamp, most_common, confidence))

            if state == COMMITTED and current_pred != committed_label:
                state = CHARGING
                charge_buffer.clear()
                charge_buffer.append(current_pred)

        # ------------------------------------------------------------
        # Display overlay
        # ------------------------------------------------------------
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
    hands.close()

    # ------------------------------------------------------------------
    # Session summary: print full record and save to a log file
    # ------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("SESSION SUMMARY")
    print("=" * 50)
    print(f"Final text: {output_text}")
    print(f"Total signs detected: "
          f"{sum(1 for _, l, _ in detection_log if l not in ('[CLEAR]', '[BACKSPACE]'))}")
    print("\nFull detection log:")
    if detection_log:
        for timestamp, label, conf in detection_log:
            if conf is not None:
                print(f"  [{timestamp}] {label}  (confidence {conf:.2f})")
            else:
                print(f"  [{timestamp}] {label}")
    else:
        print("  (no signs detected this session)")

    # Save to a timestamped log file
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