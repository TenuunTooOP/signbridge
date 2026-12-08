import argparse
import os
import pickle

import cv2
import mediapipe as mp


def extract_features(hand_landmarks):
    x_coordinates = [landmark.x for landmark in hand_landmarks.landmark]
    y_coordinates = [landmark.y for landmark in hand_landmarks.landmark]
    min_x = min(x_coordinates)
    min_y = min(y_coordinates)

    features = []
    for landmark in hand_landmarks.landmark:
        features.extend([landmark.x - min_x, landmark.y - min_y])
    return features


def main():
    parser = argparse.ArgumentParser(description="Convert collected images into landmark features.")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output", default="./data.pickle")
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        raise SystemExit(f"Data directory not found: {args.data_dir}")

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.3,
    )

    features = []
    labels = []
    skipped = 0

    try:
        for label in sorted(os.listdir(args.data_dir)):
            label_dir = os.path.join(args.data_dir, label)
            if not os.path.isdir(label_dir):
                continue

            for image_name in sorted(os.listdir(label_dir)):
                if not image_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue

                image_path = os.path.join(label_dir, image_name)
                image = cv2.imread(image_path)
                if image is None:
                    skipped += 1
                    continue

                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = hands.process(image_rgb)
                if not result.multi_hand_landmarks:
                    skipped += 1
                    continue

                features.append(extract_features(result.multi_hand_landmarks[0]))
                labels.append(label)
    finally:
        hands.close()

    if not features:
        raise SystemExit("No hands were detected in the collected images.")

    with open(args.output, "wb") as data_file:
        pickle.dump({"data": features, "labels": labels}, data_file)

    print(f"Saved {len(features)} samples to {args.output}")
    print(f"Skipped {skipped} unreadable or hand-free images")
    for label in sorted(set(labels)):
        print(f"  {label}: {labels.count(label)}")


if __name__ == "__main__":
    main()
