import os
import cv2
import numpy as np
from deepface import DeepFace

def extract_embeddings(dataset_path):
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    X, y = [], []

    for label in os.listdir(dataset_path):
        label_path = os.path.join(dataset_path, label)

        if not os.path.isdir(label_path):
            continue

        for img_name in os.listdir(label_path):
            img_path = os.path.join(label_path, img_name)

            img = cv2.imread(img_path)
            if img is None:
                continue

            try:
                embedding = DeepFace.represent(
                    img_path=img_path,
                    model_name="Facenet",
                    enforce_detection=False
                )[0]["embedding"]

                X.append(embedding)
                y.append(label)

            except Exception as e:
                print(f"Skipping {img_path}: {e}")

    if len(X) == 0:
        raise ValueError("No images found in dataset folders.")

    return np.array(X), np.array(y)
