import argparse
import json
import os

import cv2
import numpy as np


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def load_dataset(dataset_dir, width, height):
    images = []
    labels = []
    label_map = {}
    label_id = 0

    for subject in sorted(os.listdir(dataset_dir)):
        subject_path = os.path.join(dataset_dir, subject)
        if not os.path.isdir(subject_path):
            continue

        label_map[subject] = label_id
        for filename in sorted(os.listdir(subject_path)):
            filepath = os.path.join(subject_path, filename)
            image = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            image = cv2.resize(image, (width, height))
            images.append(image)
            labels.append(label_id)

        label_id += 1

    if not images:
        raise RuntimeError(f"No face images found in {dataset_dir}")

    return images, np.array(labels, dtype=np.int32), label_map


def train_recognizer(dataset_dir, model_path, labels_path, width, height):
    images, labels, label_map = load_dataset(dataset_dir, width, height)
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, labels)
    ensure_dir(os.path.dirname(model_path))
    recognizer.write(model_path)

    ensure_dir(os.path.dirname(labels_path))
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    print(f"Training finished.")
    print(f"Model saved to {model_path}")
    print(f"Label map saved to {labels_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train a face recognition model.")
    parser.add_argument(
        "--dataset-dir",
        default="dataset",
        help="Folder with one subfolder per person",
    )
    parser.add_argument(
        "--model-path",
        default="models/face_recognizer.yml",
        help="Output model file",
    )
    parser.add_argument(
        "--labels-path",
        default="models/labels.json",
        help="Output label mapping file",
    )
    parser.add_argument("--width", type=int, default=200, help="Face width")
    parser.add_argument("--height", type=int, default=200, help="Face height")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_recognizer(args.dataset_dir, args.model_path, args.labels_path, args.width, args.height)
