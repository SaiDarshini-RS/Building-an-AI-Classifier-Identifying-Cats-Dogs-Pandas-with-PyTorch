# Image Classification Using ResNet18
**Developed By: SAI DARSHINI R S**

---

## Overview
This project implements an image classification model to identify whether an image contains a **cat**, **dog**, or **panda**, using **ResNet18** with transfer learning in PyTorch.

A pretrained ResNet18 model (trained on ImageNet) is fine-tuned by replacing the final classification layer for 3 classes.

---

## Setup Instructions

### 1. Create and Activate Conda Environment
```
conda create -n torch_env python=3.10
conda activate torch_env
```
### 2. Install Dependencies
```
pip install -r requirements.txt
```
### Dataset

The dataset used consists of labeled images of cats, dogs, and pandas.

Folder Structure
data/
 ├── train/
 │     ├── cat/
 │     ├── dog/
 │     └── panda/
 ├── valid/
 │     ├── cat/
 │     ├── dog/
 │     └── panda/
 └── test/
       ├── cat/
       ├── dog/
       └── panda/

GPU / CUDA Verification

Use the following code to verify GPU availability:
```
import torch

print("CUDA available:", torch.cuda.is_available())
print("Device:", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
```
Model Architecture
Transfer Learning: ResNet18 (Pretrained)

The final layers of ResNet18 are replaced with:

Fully Connected Layer (256 neurons, ReLU)

Dropout (0.5)

Output Layer (3 neurons for cat, dog, panda)

Training Configuration
Component	Value
Loss Function	CrossEntropyLoss
Optimizer	Adam (lr = 0.001)
Epochs	3
Batch Size	10
Device	GPU (if available)
Evaluation

The notebook reports:

Training Accuracy

Validation Accuracy

Test Accuracy

Test Loss

Confusion Matrix

Prediction Samples

The best model is saved automatically as:

best_resnet18.pth

Results
Metric	Value
Training Accuracy	~95.6%
Validation Accuracy	~93.4%
Test Accuracy	~92.8%
Test Loss	0.21
