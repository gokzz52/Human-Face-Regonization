import os
import numpy as np
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from face_embeddings import extract_embeddings

# Absolute dataset path
DATASET_PATH = r"C:\Users\Gokul\Desktop\LSTM_Face_Criminal_Detection\dataset"

# Load embeddings
X, y = extract_embeddings(DATASET_PATH)

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_cat = to_categorical(y_encoded)

# Reshape for LSTM
X = X.reshape((X.shape[0], 1, X.shape[1]))

# Create model
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(1, X.shape[2])),
    Dropout(0.3),
    LSTM(64),
    Dense(64, activation="relu"),
    Dense(y_cat.shape[1], activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Train model
model.fit(X, y_cat, epochs=10, batch_size=8)

# Ensure models folder exists
os.makedirs("models", exist_ok=True)

# SAVE MODEL PROPERLY
model.save("models/lstm_model.h5", save_format="h5")

print("✅ Model saved successfully to models/lstm_model.h5")
