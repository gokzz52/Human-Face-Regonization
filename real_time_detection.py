import cv2
import os
import numpy as np
from deepface import DeepFace
from numpy.linalg import norm

# ===============================
# CONFIGURATION (IMPORTANT)
# ===============================
DATASET_PATH = r"D:\LSTM_Face_Criminal_Detection\dataset"

CRIMINAL_THRESHOLD = 0.72
MISSING_THRESHOLD = 0.72
REQUIRED_MATCHES = 2
MIN_FACE_SIZE = 40    


# ===============================
# HELPER FUNCTION
# ===============================
def cosine_similarity(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))


# ===============================
# LOAD DATASET EMBEDDINGS
# ===============================
criminal_embeddings = []
missing_embeddings = []

print("🔄 Loading dataset embeddings...")

for label in ["criminal", "missing"]:
    folder = os.path.join(DATASET_PATH, label)

    if not os.path.exists(folder):
        raise FileNotFoundError(f"Folder not found: {folder}")

    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)

        try:
            embedding = DeepFace.represent(
                img_path=img_path,
                model_name="Facenet",
                enforce_detection=False
            )[0]["embedding"]

            if label == "criminal":
                criminal_embeddings.append(embedding)
            else:
                missing_embeddings.append(embedding)

        except Exception as e:
            print(f"Skipping {img_path}: {e}")

print("✅ Embeddings loaded")
print(f"Criminal images: {len(criminal_embeddings)}")
print(f"Missing images : {len(missing_embeddings)}")


# ===============================
# START WEBCAM
# ===============================
cap = cv2.VideoCapture(1)

print("📷 Webcam started. Press Q to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
       faces = DeepFace.extract_faces(
           img_path=frame,
           detector_backend="opencv",
           enforce_detection=False
)
    except:
        faces = []

    for face in faces:
        x = face["facial_area"]["x"]
        y = face["facial_area"]["y"]
        w = face["facial_area"]["w"]
        h = face["facial_area"]["h"]

        # Ignore very small faces
        if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
            continue

        face_img = frame[y:y+h, x:x+w]

        try:
            live_embedding = DeepFace.represent(
                img_path=face_img,
                model_name="Facenet",
                enforce_detection=False
            )[0]["embedding"]

            criminal_hits = 0
            missing_hits = 0

            # Compare with criminal embeddings
            for emb in criminal_embeddings:
                if cosine_similarity(live_embedding, emb) > CRIMINAL_THRESHOLD:
                    criminal_hits += 1

            # Compare with missing embeddings
            for emb in missing_embeddings:
                if cosine_similarity(live_embedding, emb) > MISSING_THRESHOLD:
                    missing_hits += 1

            # FINAL DECISION
            if criminal_hits >= REQUIRED_MATCHES:
                color = (0, 0, 255)       # 🔴 Red
                label = "CRIMINAL"
            elif missing_hits >= REQUIRED_MATCHES:
                color = (0, 255, 255)     # 🟡 Yellow
                label = "MISSING PERSON"
            else:
                color = (0, 255, 0)       # 🟢 Green
                label = "UNKNOWN"

        except:
            color = (0, 255, 0)
            label = "UNKNOWN"

        # DRAW RESULT
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

    cv2.imshow("Real-Time Criminal & Missing Person Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
