import os
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)

# =========================
# Load Dataset
# =========================

(X_train, y_train), (X_test, y_test) = mnist.load_data()


# Normalize :-
# here X data has value 0 to 255. so we convert them into (0-1)
# so now range is 0-1
X_train = X_train / 255.0
X_test = X_test / 255.0

# Reshape

X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

print("Training Shape :", X_train.shape)
print("Testing Shape  :", X_test.shape)

# =========================
# CNN Model
# =========================

model = Sequential()

model.add(
    Conv2D(
        filters=32,
        kernel_size=(3, 3),
        activation="relu",
        input_shape=(28, 28, 1)
    )
)

model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(
    Conv2D(
        filters=64,
        kernel_size=(3, 3),
        activation="relu"
    )
)

model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())

model.add(Dense(128, activation="relu"))

model.add(Dropout(0.3))

model.add(Dense(10, activation="softmax"))

# =========================
# Compile
# =========================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# =========================
# Train
# =========================

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.1
)

# =========================
# Evaluate
# =========================

loss, accuracy = model.evaluate(X_test, y_test)

print(f"\nTest Accuracy: {accuracy:.4f}")

# =========================
# Save Model
# =========================

os.makedirs("models", exist_ok=True)

model.save(r"Deep Learning\Project\HandWritten Digit Recognizer\models\digit_cnn.keras")

print("\nModel Saved Successfully!")

# =========================
# Accuracy Graph
# =========================

plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])

plt.show()