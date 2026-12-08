import argparse
import pickle

import cv2
import mediapipe as mp
import numpy as np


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
    parser = argparse.ArgumentParser(description="Run live sign recognition.")
    parser.add_argument("--model", default="./model.p")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    with open(args.model, "rb") as model_file:
        model_dict = pickle.load(model_file)

    model = model_dict["model"]
    feature_count = model_dict.get("feature_count")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera index {args.camera}")

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3,
    )

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

                features = extract_features(hand_landmarks)
                if feature_count is not None and len(features) != feature_count:
                    cv2.putText(
                        frame,
                        "Model feature mismatch",
                        (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
                else:
                    prediction = model.predict([np.asarray(features)])
                    predicted_label = str(prediction[0])
                    x_coordinates = [landmark.x for landmark in hand_landmarks.landmark]
                    y_coordinates = [landmark.y for landmark in hand_landmarks.landmark]
                    x1 = int(min(x_coordinates) * frame.shape[1])
                    y1 = int(min(y_coordinates) * frame.shape[0])
                    cv2.putText(
                        frame,
                        predicted_label,
                        (x1, max(y1 - 10, 30)),
                        cv2.FONT_HERSHEY_TRIPLEX,
                        1.3,
                        (0, 0, 0),
                        3,
                        cv2.LINE_AA,
                    )

            cv2.putText(
                frame,
                "Press Esc to exit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Sign language recognition", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
