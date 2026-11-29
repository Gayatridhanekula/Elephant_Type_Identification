# Deep Learning-Based Image Classification

## Project Overview

This repository contains two deep learning image classification applications developed using Python and neural network architectures.

The project focuses on:
1. Elephant Type Identification – Classification of African and Asian elephants.
2. MNIST Handwritten Digit Classification – Recognition of handwritten digits from 0 to 9.

Different neural network architectures are implemented, trained, tested, and compared to evaluate their classification performance.

---

# Project 1: Elephant Type Identification

## Description

Elephant Type Identification is a deep learning-based image classification system that identifies whether an elephant belongs to the African or Asian category using input images.

## Models Implemented
- Artificial Neural Network (ANN)
- Convolutional Neural Network (CNN)
- Custom ConvNet
- EfficientNetB0
- ResNet50

## Technologies Used
- Python
- TensorFlow and Keras
- OpenCV
- NumPy
- Matplotlib
- Flask

## Model Performance

| Model | Test Accuracy |
|---|---:|
| ANN | 50.05% |
| CNN | 98.75% |
| Custom ConvNet | 83.52% |
| EfficientNetB0 | 57.01% |
| ResNet50 | 67.55% |

## Features
- Elephant image classification
- Image preprocessing
- Multiple deep learning architectures
- Model accuracy comparison
- Image prediction
- Web-based prediction interface

---

# Project 2: MNIST Handwritten Digit Classification

## Description

This project recognizes handwritten digits using the MNIST dataset. It implements and compares Multilayer Perceptron (MLP) and Convolutional Neural Network (CNN) architectures using PyTorch.

## Dataset
- Training images: 60,000
- Testing images: 10,000
- Image size: 28 × 28 pixels
- Classes: 0 to 9

## Models Implemented
- Multilayer Perceptron (MLP)
- Convolutional Neural Network (CNN)

## Technologies Used
- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib

## Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 64 |
| Epochs | 10 |
| Loss Function | CrossEntropyLoss |
| Random Seed | 42 |

## Model Performance

| Model | Test Accuracy |
|---|---:|
| MLP | 97.95% |
| CNN | 99.11% |

## Features
- Automatic MNIST dataset download
- Image normalization
- MLP and CNN model training
- Handwritten digit prediction
- Model accuracy evaluation
- Prediction visualization
- Performance comparison graph

---

# Repository Structure

```text
Elephant_Type_Identification/
│
├── Elephant Type Identification/
│   ├── Dataset/
│   ├── Models/
│   ├── Python files
│   └── Web application files
│
├── MNIST_Classification/
│   ├── data/
│   ├── models/
│   ├── model.py
│   ├── train.py
│   ├── predict.py
│   ├── compare.py
│   ├── requirements.txt
│   └── README.md
│
└── README.md
```

*Note: Adjust the repository structure above to match the actual folder names in your project.*

---

# How to Run MNIST Classification

### 1. Navigate to the MNIST folder

```bash
cd MNIST_Classification
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the models

```bash
python train.py
```

### 4. Run digit prediction

```bash
python predict.py
```

### 5. Generate the comparison graph

```bash
python compare.py
```

---

# Conclusion

This repository demonstrates the application of deep learning techniques to two image classification problems.

The Elephant Type Identification project explores multiple neural network and transfer learning architectures for animal image classification.

The MNIST project demonstrates handwritten digit recognition using M
