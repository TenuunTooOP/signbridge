#

https://github.com/Mcootauc/Live-Sign-Language-Recognition/assets/73667103/0375e942-260a-4122-b542-d3ac0c91faf5

 🤟Sign Language Recognition🤟
This project harnesses the power of machine learning (ML) and image processing to create an innovative solution for real-time sign language recognition. Using a webcam, the system can recognize and interpret sign language gestures, making communication more accessible for those who rely on sign language.

## 🔗 Developers
* [@Mitchell Cootauco](https://github.com/Mcootauc)
* [@Owen Hunger](https://github.com/ohunger)
* [@Evan Yu](https://github.com/yuevan10284)

## Tech Stack
![Python](https://img.shields.io/badge/-Python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
* Main programming language used.

![MediaPipe](https://img.shields.io/badge/-MediaPipe-34A853?style=for-the-badge&logo=google&logoColor=white)
* Used for real-time hand tracking and gesture recognition.

## Setup

Python 3.9 or newer and a webcam are required.

```bash
cd /Users/MUNHSON/Documents/signbridge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS, allow Terminal or VS Code to access the camera in
`System Settings > Privacy & Security > Camera`.

## Train a model

Collect 100 images for A, B, C, D, and E:

```bash
python collect_imgs.py --labels A B C D E --samples 100 --camera 0
```

For each label, position the hand gesture in the camera window and press `Q`.
The script collects all configured samples, then moves to the next label.
Press `Esc` at any time to stop collection.

To collect custom labels instead:

```bash
python collect_imgs.py --labels HELLO YES NO --samples 100
```

Convert the images into normalized hand-landmark features:

```bash
python create_dataset.py
```

The generated `data.pickle` file contains the extracted samples. Train the
random forest model and save it as `model.p`:

```bash
python train_classifier.py
```

The training output includes test accuracy and a classification report.

## Run live recognition

```bash
python inference_classifier.py --camera 0
```

Perform a trained gesture in front of the webcam. Press `Esc` to close the
recognition window.

If the default camera is unavailable, try `--camera 1` or `--camera 2`.
