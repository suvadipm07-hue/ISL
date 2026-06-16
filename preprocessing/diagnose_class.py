"""
diagnose_class.py
Diagnoses why specific classes (e.g. Q, K, E) have low detection rates
or poor predictions. Saves annotated sample images so you can SEE what
MediaPipe detects (or fails to detect) for each problem class, and
reports WHICH preprocessing variant (original, skin_tone, contrast,
etc.) succeeded for each image.

Run from inside the 'preprocessing' folder:
    python diagnose_class.py Q K E
"""

import cv2
import mediapipe as mp
import os
import sys
from collections import Counter

# Reuse the exact preprocessing logic from extract_landmarks.py so this
# diagnostic matches what the real extraction pipeline does.
from extract_landmarks import get_preprocessing_variants, is_grayscale_like

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

DATASET_PATH = "../dataset"
OUTPUT_DIR = "../outputs/diagnostics"

SAMPLES_PER_CLASS = 6  # how many sample images to inspect per class


def main():
    if len(sys.argv) < 2:
        print("Usage: python diagnose_class.py <CLASS1> <CLASS2> ...")
        print("Example: python diagnose_class.py Q K E")
        return

    target_classes = sys.argv[1:]

    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for label in target_classes:
        class_dir = os.path.join(DATASET_PATH, label)

        if not os.path.isdir(class_dir):
            print(f"[{label}] Folder not found: {class_dir}")
            continue

        images = sorted([f for f in os.listdir(class_dir)
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

        print(f"\n{'=' * 50}")
        print(f"Class: {label}  ({len(images)} total images)")
        print(f"{'=' * 50}")

        out_class_dir = os.path.join(OUTPUT_DIR, label)
        os.makedirs(out_class_dir, exist_ok=True)

        detected_count = 0
        two_hand_count = 0
        sample_count = 0
        variant_success_counter = Counter()
        grayscale_count = 0

        for img_name in images:
            img_path = os.path.join(class_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue

            if is_grayscale_like(img):
                grayscale_count += 1

            result = None
            variant_used = None
            for vname, variant in get_preprocessing_variants(img):
                rgb = cv2.cvtColor(variant, cv2.COLOR_BGR2RGB)
                candidate = hands.process(rgb)
                if candidate.multi_hand_landmarks:
                    result = candidate
                    variant_used = vname
                    break

            if result:
                detected_count += 1
                variant_success_counter[variant_used] += 1
                n_hands = len(result.multi_hand_landmarks)
                if n_hands == 2:
                    two_hand_count += 1
            else:
                variant_success_counter["none"] += 1

            # Save first N images as annotated samples for visual check
            if sample_count < SAMPLES_PER_CLASS:
                annotated = img.copy()
                if result:
                    for hl in result.multi_hand_landmarks:
                        mp_draw.draw_landmarks(annotated, hl, mp_hands.HAND_CONNECTIONS)
                    status = f"DETECTED ({variant_used}, {n_hands} hand(s))"
                else:
                    status = "NOT DETECTED"

                cv2.putText(annotated, status, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0) if result else (0, 0, 255), 2)

                out_path = os.path.join(out_class_dir, f"sample_{sample_count}_{img_name}")
                cv2.imwrite(out_path, annotated)
                sample_count += 1

        rate = 100 * detected_count / max(len(images), 1)
        gray_rate = 100 * grayscale_count / max(len(images), 1)

        print(f"Detection rate: {detected_count}/{len(images)} ({rate:.1f}%)")
        print(f"Both-hands detected: {two_hand_count}")
        print(f"Grayscale/silhouette-style images: {grayscale_count}/{len(images)} ({gray_rate:.1f}%)")
        print("Which preprocessing variant succeeded:")
        for vname, count in variant_success_counter.most_common():
            print(f"    {vname}: {count}")
        print(f"Sample annotated images saved to: {out_class_dir}/")

        if rate < 30:
            print(f"\n  -> '{label}' has VERY LOW detection. Likely causes:")
            print("     - Hands overlap/interlock heavily (MediaPipe can't separate them)")
            print("     - Images are grayscale/silhouette with no color signal")
            print("     - Images are cropped too tight / hand partially out of frame")
        elif rate < 60:
            print(f"\n  -> '{label}' has LOW detection. Check sample images for")
            print("     unusual hand orientation, overlap, or occlusion.")

        if "none" in variant_success_counter and \
           variant_success_counter["none"] > 0 and \
           grayscale_count / max(len(images), 1) > 0.5:
            print(f"\n  -> Most '{label}' images are grayscale AND many still")
            print("     fail even after skin-tone colorization. This points to")
            print("     heavy finger/hand overlap as the dominant problem, not")
            print("     just missing color -- see annotated samples to confirm.")

    hands.close()
    print(f"\nAll diagnostics saved under: {OUTPUT_DIR}/")
    print("Open the annotated sample images to SEE what MediaPipe sees.")


if __name__ == "__main__":
    main()
