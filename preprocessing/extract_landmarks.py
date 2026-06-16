"""
extract_landmarks.py
Extracts normalized 21-point hand landmarks (x, y, z) from BOTH hands
in dataset images and saves them as a CSV file.

Feature vector layout (126 values total):
  [0:63]   -> Left hand  (21 landmarks x 3) — zeros if not detected
  [63:126] -> Right hand (21 landmarks x 3) — zeros if not detected

Robustness:
  Some dataset images are poorly lit / low contrast and MediaPipe fails
  to detect a hand on the first try. For each image we try a small set
  of preprocessing variants (original, brightened, contrast-enhanced,
  sharpened) and keep the first one that produces a detection. This
  significantly improves the detection rate on noisy datasets without
  changing the underlying hand pose.

Run from inside the 'preprocessing' folder:
    python extract_landmarks.py
"""

import cv2
import mediapipe as mp
import os
import csv
import numpy as np

mp_hands = mp.solutions.hands

DATASET_PATH = "../dataset"
OUTPUT_CSV = "../data/landmarks.csv"

NUM_LANDMARKS = 21
FEATURES_PER_HAND = NUM_LANDMARKS * 3  # 63
TOTAL_FEATURES = FEATURES_PER_HAND * 2  # 126 (left + right)


# ----------------------------------------------------------------------
# Image preprocessing variants used to rescue hard-to-detect images
# ----------------------------------------------------------------------
def is_grayscale_like(img, tolerance=8):
    """
    Detect images that are effectively grayscale (R≈G≈B for most pixels),
    e.g. silhouette-style dataset images. MediaPipe's hand model relies
    on color/skin-tone cues, so these need special handling.
    """
    b, g, r = cv2.split(img)
    diff_rg = np.abs(r.astype(int) - g.astype(int))
    diff_gb = np.abs(g.astype(int) - b.astype(int))
    return (np.mean(diff_rg) < tolerance) and (np.mean(diff_gb) < tolerance)


def colorize_to_skin_tone(img):
    """
    Map a grayscale/silhouette image to a skin-toned RGB image.
    Bright pixels (the hand) become a flesh tone; dark pixels (background)
    stay dark. This gives MediaPipe's color-based detector something to
    work with on silhouette-style dataset images, where R==G==B everywhere.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Normalize so the hand (brighter region) spans the full range
    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    # Build a skin-tone mapping: background stays near-black,
    # foreground maps into a peach/skin color range (BGR order)
    lut_b = np.clip(norm.astype(np.float32) * 0.55, 0, 180).astype(np.uint8)
    lut_g = np.clip(norm.astype(np.float32) * 0.70 + 10, 0, 200).astype(np.uint8)
    lut_r = np.clip(norm.astype(np.float32) * 0.85 + 20, 0, 240).astype(np.uint8)

    colorized = cv2.merge((lut_b, lut_g, lut_r))
    return colorized


def get_preprocessing_variants(img):
    """Yield a list of (name, image) variants to try MediaPipe on."""
    variants = [("original", img)]

    grayscale_input = is_grayscale_like(img)

    if grayscale_input:
        # Silhouette/grayscale images: skin-tone colorization first,
        # since this addresses the root cause (no color signal) rather
        # than just adjusting brightness/contrast of a colorless image.
        colorized = colorize_to_skin_tone(img)
        variants.append(("skin_tone", colorized))

        # Also try CLAHE-enhanced colorized version
        lab = cv2.cvtColor(colorized, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l)
        lab_eq = cv2.merge((l_eq, a, b))
        colorized_contrast = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
        variants.append(("skin_tone_contrast", colorized_contrast))

    # Brighten (helps dark/underexposed images)
    bright = cv2.convertScaleAbs(img, alpha=1.0, beta=40)
    variants.append(("brightened", bright))

    # Contrast enhance via CLAHE on the L channel (LAB color space)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge((l_eq, a, b))
    contrast = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
    variants.append(("contrast", contrast))

    # Sharpen (helps slightly blurry images)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharp = cv2.filter2D(img, -1, kernel)
    variants.append(("sharpened", sharp))

    return variants


# ----------------------------------------------------------------------
# Landmark normalization (per hand)
# ----------------------------------------------------------------------
def normalize_single_hand(landmarks):
    """
    Convert raw MediaPipe landmarks for ONE hand into a wrist-relative,
    scale-normalized 63-dimensional feature vector.

    1. Subtract the wrist coordinate from all 21 points
       -> translation invariance (position in frame doesn't matter)
    2. Divide by the distance between wrist and middle-finger MCP (landmark 9)
       -> scale invariance (distance from camera doesn't matter)
    """
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])

    wrist = coords[0].copy()
    coords -= wrist

    scale = np.linalg.norm(coords[9])
    if scale > 1e-6:
        coords /= scale

    return coords.flatten()  # 63 values


def landmarks_to_feature_vector(result):
    """
    Build a fixed 126-value feature vector from a MediaPipe result.

    Hands are placed into LEFT/RIGHT slots based on MediaPipe's
    handedness classification, so the feature ordering is consistent
    across all samples (left hand always occupies [0:63], right hand
    always occupies [63:126]). If a hand is missing, its slot is zeros.

    NOTE: MediaPipe's handedness label is based on the hand as seen by
    the camera (i.e. already mirrored for a "selfie view"). The webcam
    inference script applies the same convention, so training and
    inference stay consistent.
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


# ----------------------------------------------------------------------
# Main extraction loop
# ----------------------------------------------------------------------
def main():
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.4,  # lowered to catch harder images
        min_tracking_confidence=0.4
    )

    rows = []
    total_images = 0
    two_hand_count = 0

    classes = sorted(
        d for d in os.listdir(DATASET_PATH)
        if os.path.isdir(os.path.join(DATASET_PATH, d))
    )

    if not classes:
        print(f"No class folders found in '{DATASET_PATH}'.")
        print("Make sure your dataset is placed as: dataset/A/, dataset/B/, ... etc.")
        return

    for label in classes:
        class_dir = os.path.join(DATASET_PATH, label)
        images = [f for f in os.listdir(class_dir)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        print(f"Processing '{label}': {len(images)} images")
        detected = 0
        two_hand_local = 0

        for img_name in images:
            total_images += 1
            img_path = os.path.join(class_dir, img_name)
            img = cv2.imread(img_path)

            if img is None:
                continue

            result = None
            for _, variant in get_preprocessing_variants(img):
                rgb = cv2.cvtColor(variant, cv2.COLOR_BGR2RGB)
                candidate = hands.process(rgb)
                if candidate.multi_hand_landmarks:
                    result = candidate
                    break  # stop at the first variant that finds a hand

            if result is None:
                continue

            features = landmarks_to_feature_vector(result)
            if features is None:
                continue

            rows.append(list(features) + [label])
            detected += 1
            if len(result.multi_hand_landmarks) == 2:
                two_hand_local += 1

        two_hand_count += two_hand_local
        print(f"  -> Hand detected in {detected}/{len(images)} images "
              f"({two_hand_local} with both hands)")

    hands.close()

    # Build CSV header:
    # left_x1,left_y1,left_z1,...,left_x21,left_y21,left_z21,
    # right_x1,right_y1,right_z1,...,right_x21,right_y21,right_z21,
    # label
    header = []
    for side in ("left", "right"):
        for i in range(1, NUM_LANDMARKS + 1):
            header += [f"{side}_x{i}", f"{side}_y{i}", f"{side}_z{i}"]
    header.append("label")

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print("\n--------------------------------------------------")
    print(f"Done. Saved {len(rows)} samples to '{OUTPUT_CSV}'")
    print(f"Overall detection rate: {len(rows)}/{total_images} "
          f"({100 * len(rows) / max(total_images, 1):.1f}%)")
    print(f"Samples with both hands detected: {two_hand_count}")
    print(f"Feature vector size: {TOTAL_FEATURES} "
          f"(63 left-hand + 63 right-hand)")
    print("--------------------------------------------------")

    if len(rows) / max(total_images, 1) < 0.6:
        print("\nWARNING: Detection rate is below 60%.")
        print("Possible causes: hands cut off at edges, very low resolution,")
        print("or unusual hand poses in the dataset images.")


if __name__ == "__main__":
    main()
