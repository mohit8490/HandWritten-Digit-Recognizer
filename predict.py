import cv2
import numpy as np

from tensorflow.keras.models import load_model

# Load Model

model = load_model(r"Deep Learning\Project\HandWritten Digit Recognizer\models\digit_cnn.keras")

# Load Image

image_path = (r"Deep Learning\Project\HandWritten Digit Recognizer\images\sample_digit.png")

img = cv2.imread(
    image_path,
    cv2.IMREAD_GRAYSCALE
)

if img is None:
    print("Image not found!")
    exit()

# Resize

img = cv2.resize(img, (28, 28))

# Invert Colors

img = 255 - img

# Normalize

img = img / 255.0

# Reshape

img = img.reshape(1, 28, 28, 1)

# Prediction

prediction = model.predict(img)

digit = np.argmax(prediction)

confidence = np.max(prediction) * 100

print(f"Predicted Digit : {digit}")
print(f"Confidence      : {confidence:.2f}%")