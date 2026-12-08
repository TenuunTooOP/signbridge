import argparse
import os
import cv2


def parse_args():
    parser = argparse.ArgumentParser(description="Collect hand-sign training images.")
    parser.add_argument("--labels", nargs="+", default=["A", "B", "C", "D", "E"])
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--data-dir", default="./data")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.samples < 1:
        raise SystemExit("--samples must be at least 1")

    os.makedirs(args.data_dir, exist_ok=True)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera index {args.camera}")

    print("Press Q when ready for a label.")
    print("Press Esc to stop collection.")

    try:
        for label in args.labels:
            label_dir = os.path.join(args.data_dir, label)
            os.makedirs(label_dir, exist_ok=True)

            print(f"\nPrepare gesture: {label}")
            while True:
                ret, frame = cap.read()
                if not ret:
                    raise SystemExit("Failed to read from camera")

                cv2.putText(
                    frame,
                    f"Label {label}: press Q to start",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("Sign data collection", frame)
                key = cv2.waitKey(25) & 0xFF
                if key == ord("q"):
                    break
                if key == 27:
                    raise SystemExit

            for counter in range(args.samples):
                ret, frame = cap.read()
                if not ret:
                    raise SystemExit("Failed to read from camera")

                cv2.putText(
                    frame,
                    f"{label}: {counter + 1}/{args.samples}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("Sign data collection", frame)
                cv2.imwrite(os.path.join(label_dir, f"{counter:04d}.jpg"), frame)

                key = cv2.waitKey(25) & 0xFF
                if key == 27:
                    raise SystemExit

            print(f"Collected {args.samples} images for {label}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()