# ==========================================
# MNIST Dataset Exploration
# ==========================================

from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt

# Load Dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# ==========================================
# Dataset Information
# ==========================================



# X_train -> 3D array containing training images (60000, 28, 28)

# y_train -> 1D array containing labels for training images (60000,)

# X_test -> 3D array containing testing images (10000, 28, 28)

# y_test -> 1D array containing labels for testing images (10000,)


# X_train is a 3D NumPy array.
# Shape = (60000, 28, 28)
# 60000 -> Number of training images
# 28 -> Height of each image in pixels
# 28 -> Width of each image in pixels







# X_train contains 60,000 handwritten digit images
# Each image is 28 x 28 pixels

print("Training Images Shape :", X_train.shape)

# X_test contains 10,000 handwritten digit images

print("Testing Images Shape  :", X_test.shape)

# Labels for training images

print("Training Labels Shape :", y_train.shape)

# Labels for testing images

print("Testing Labels Shape  :", y_test.shape)

# ==========================================
# Sample Label
# ==========================================

print("\nFirst Training Label :", y_train[0])

# Output may be:
# 5

# This means the first image represents digit 5.

# ==========================================
# Sample Image Array
# ==========================================

print("\nPixel Values of First Image:\n")
print(X_train[0])

# Pixel values range from 0 to 255
# 0   = Black
# 255 = White

# ==========================================
# Display First Image
# ==========================================

plt.imshow(X_train[0], cmap="gray")
plt.title(f"Digit = {y_train[0]}")
plt.show()

# ==========================================
# Display Multiple Images
# ==========================================

for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(X_train[i], cmap="gray")
    plt.title(y_train[i])
    plt.axis("off")

plt.show()

# ==========================================
# Data Type
# ==========================================

print("\nData Type :", X_train.dtype)

# Usually uint8

# ==========================================
# Pixel Range
# ==========================================

print("\nMinimum Pixel Value :", X_train.min())
print("Maximum Pixel Value :", X_train.max())

# Output:
# Min = 0
# Max = 255

# ==========================================
# Number of Classes
# ==========================================

unique_digits = set(y_train)

print("\nUnique Digits :", unique_digits)
print("Number of Classes :", len(unique_digits))

# Digits:
# 0,1,2,3,4,5,6,7,8,9




# X_train:
# 60,000 images used for training

# y_train:
# Labels corresponding to training images

# X_test:
# 10,000 images used for testing

# y_test:
# Labels corresponding to testing images

# Shape of one image:
# (28, 28)

# Total pixels:
# 28 * 28 = 784

# Pixel range:
# 0 to 255

# Number of classes:
# 10 digits (0-9)