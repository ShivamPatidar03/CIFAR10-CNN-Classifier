# CNN for CIFAR-10 Image Classification

A clean and simple implementation of a Convolutional Neural Network (CNN) in PyTorch to classify images from the **CIFAR-10** dataset.

## 📊 Dataset Overview
The **CIFAR-10** dataset consists of 60,000 32x32 color images in 10 classes, with 6,000 images per class. There are 50,000 training images and 10,000 test images.
The classes are:
- Airplane ✈️
- Automobile 🚗
- Bird 🐦
- Cat 🐱
- Deer 🦌
- Dog 🐶
- Frog 🐸
- Horse 🐴
- Ship 🚢
- Truck 🚛

## 🧠 Model Architecture
The CNN model features three convolutional blocks followed by fully connected layers:
1. **Convolutional Block 1**:
   - `Conv2d` (3 channels input $\rightarrow$ 32 channels output, 3x3 kernel, padding 1)
   - `ReLU` activation
   - `MaxPool2d` (2x2 kernel, stride 2)
2. **Convolutional Block 2**:
   - `Conv2d` (32 channels input $\rightarrow$ 64 channels output, 3x3 kernel, padding 1)
   - `ReLU` activation
   - `MaxPool2d` (2x2 kernel, stride 2)
3. **Convolutional Block 3**:
   - `Conv2d` (64 channels input $\rightarrow$ 128 channels output, 3x3 kernel, padding 1)
   - `ReLU` activation
   - `MaxPool2d` (2x2 kernel, stride 2)
4. **Fully Connected Layers**:
   - Flattening Layer ($4 \times 4 \times 128 = 2048$ features)
   - `Linear` (2048 $\rightarrow$ 256) + `ReLU` activation
   - `Linear` (256 $\rightarrow$ 10) for class logits

## ⚙️ Hyperparameters & Training
- **Loss Function**: Cross-Entropy Loss
- **Optimizer**: Adam
- **Batch Size**: 64
- **Epochs**: 10
- **Training Performance**: Epoch 10 training loss of `~0.142`
- **Test Accuracy**: **75.55%**

## 🚀 How to Run

### 1. Prerequisites
Make sure you have Python, PyTorch, and Jupyter installed. You can install the dependencies via pip:
```bash
pip install torch torchvision jupyter
```

### 2. Running the Notebook
Clone this repository, navigate to the folder, and run:
```bash
jupyter notebook CNN_for_CIFAR10.ipynb
```
Execute the cells to download the dataset, inspect the train set, build the architecture, and train/evaluate the model.
