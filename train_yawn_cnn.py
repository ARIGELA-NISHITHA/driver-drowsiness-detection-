import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -------------------
# Configuration
# -------------------
IMG_SIZE = 64
BATCH_SIZE = 32
DATASET_DIR = "datasets/yawn"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "yawn_model.h5")

os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------
# Data Generator
# -------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training",
    shuffle=True
)

val = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation",
    shuffle=False
)

# -------------------
# Model
# -------------------
model = Sequential([
    Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------
# Training
# -------------------
history = model.fit(
    train,
    validation_data=val,
    epochs=10,
    steps_per_epoch=train.samples // BATCH_SIZE,
    validation_steps=val.samples // BATCH_SIZE
)

# -------------------
# Save Model
# -------------------
model.save(MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")
