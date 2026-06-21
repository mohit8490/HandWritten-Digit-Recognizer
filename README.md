# 🧠 Handwritten Digit Recognizer using CNN

A Deep Learning project that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN) trained on the MNIST dataset.

---

## 📌 Project Overview

This project uses a Convolutional Neural Network (CNN) to classify handwritten digits from grayscale images. The model is trained on the MNIST dataset, which contains thousands of labeled digit images.

The trained model can predict digits from custom images and can also be integrated into a Streamlit web application for real-time predictions.

---

## 🚀 Features

* Handwritten digit recognition (0–9)
* CNN-based image classification
* MNIST dataset support
* Model training and evaluation
* Custom image prediction
* Streamlit web application
* High accuracy (~99%)

---

## 🛠️ Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* OpenCV
* Matplotlib
* Streamlit

---

## 📂 Project Structure

```text
HandWritten Digit Recognizer/
│
├── images/
│   └── sample_digit.png
│
├── models/
│   └── digit_cnn.keras
│
├── app.py
├── train.py
├── predict.py
├── learn.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📊 Dataset

### MNIST Dataset

* 60,000 Training Images
* 10,000 Testing Images
* Image Size: 28 × 28 Pixels
* Classes: 10 (Digits 0–9)

Dataset is automatically downloaded using TensorFlow.

---

## 🏗️ CNN Architecture

```text
Input Layer (28x28x1)
        ↓
Conv2D (32 Filters)
        ↓
MaxPooling2D
        ↓
Conv2D (64 Filters)
        ↓
MaxPooling2D
        ↓
Flatten
        ↓
Dense (128 Neurons)
        ↓
Dropout (0.3)
        ↓
Dense (10 Neurons - Softmax)
```

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/mohit8490/HandWritten-Digit-Recognizer.git
```

### Navigate to Project

```bash
cd HandWritten-Digit-Recognizer
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🏋️ Train the Model

```bash
python train.py
```

The trained model will be saved inside:

```text
models/digit_cnn.keras
```

---

## 🔍 Predict a Digit

Place an image inside the `images` folder and run:

```bash
python predict.py
```

Example Output:

```text
Predicted Digit : 5
Confidence      : 99.87%
```

---

## 🌐 Run Web Application

```bash
streamlit run app.py
```

Open your browser and upload a handwritten digit image to get predictions.

---

## 📈 Results

| Metric            | Value |
| ----------------- | ----- |
| Training Accuracy | ~99%  |
| Testing Accuracy  | ~99%  |
| Classes           | 10    |
| Dataset           | MNIST |

---

## 🎯 Learning Outcomes

Through this project, I learned:

* Deep Learning Fundamentals
* Convolutional Neural Networks (CNN)
* Image Preprocessing
* Model Training and Evaluation
* TensorFlow & Keras
* Computer Vision Basics
* Model Deployment using Streamlit

---

## 🔮 Future Improvements

* Data Augmentation
* Drawing Canvas for Real-Time Digit Input
* TensorBoard Integration
* Model Quantization
* Flask/FastAPI Deployment
* Docker Containerization

---

## 👨‍💻 Author

**Mohit Choudhary**

Aspiring AI/ML Engineer passionate about Deep Learning, Computer Vision, and Machine Learning projects.

---

## ⭐ Support

If you found this project useful, consider giving it a star on GitHub.
