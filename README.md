# 🩺 Chest X-Ray Pneumonia Detection using Deep Learning

## 📌 Project Overview

This project implements a deep learning pipeline to detect Pneumonia from chest X-ray images using transfer learning.

The model is built using TensorFlow and MobileNetV2 as a pretrained backbone.

---

## 📊 Dataset

Dataset: Chest X-Ray Images (Pneumonia)  
Source: Kaggle

The dataset contains two classes:
- Normal
- Pneumonia

---

## 🧠 Methodology

The pipeline includes:

1. Data loading and preprocessing
2. Data visualization
3. Handling class imbalance using class weights
4. Transfer learning with MobileNetV2 (feature extraction)
5. Model training with EarlyStopping
6. Performance evaluation on unseen test data

---

## ⚙️ Model Architecture

- Pretrained MobileNetV2 (frozen)
- Global Average Pooling
- Dense layer with Dropout
- Binary classification output (Sigmoid)

Loss Function: Binary Crossentropy  
Optimizer: Adam  
EarlyStopping used to prevent overfitting

---

## 📈 Results

| Metric | Value |
|--------|-------|
| Test Accuracy | 81% |
| Pneumonia Recall | 0.98 |
| Normal Recall | 0.53 |

### Confusion Matrix

- False Negatives: 8
- False Positives: 110

---

## 🖥 Interactive Demo

This project also includes a Gradio-based mini application.

To run locally:

```bash
cd app
python app.py

---

## 🏥 Medical Insight

The model prioritizes high recall for Pneumonia cases (98%), which is desirable in medical screening applications.

It minimizes the risk of missing infected patients.

---

## 🚀 Future Improvements

- Fine-tuning deeper layers
- Threshold optimization
- Advanced augmentation
- Model ensembling

---

## 🛠 Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scikit-learn

---

## 📌 How to Run

```bash
pip install -r requirements.txt