# ResNet-18 from Scratch for CIFAR-10

A PyTorch implementation of **ResNet-18** built completely from scratch and trained on the **CIFAR-10** dataset. The project focuses on implementing residual learning, experimenting with learning rate schedulers, and monitoring training with TensorBoard.

---

## Features

- ResNet-18 implemented from scratch using PyTorch
- Residual Blocks with identity/shortcut connections
- Batch Normalization
- Data Augmentation
  - Random Crop
  - Random Horizontal Flip
  - Color Jitter
  - Gaussian Noise (randomly applied during training)
- AdamW Optimizer
- TensorBoard logging
- Learning Rate Scheduler experiments
  - ReduceLROnPlateau
  - CosineAnnealingLR
- Adaptive Average Pooling
- CIFAR-10 classification

---

## Project Structure

```
.
├── data/
├── Logs/
├── model.py
├── train.py
├── README.md
└── requirements.txt
```

---

## Dataset

The model is trained on the **CIFAR-10** dataset.

- 10 classes
- 60,000 images
- Image size: **32 × 32**
- 50,000 training images
- 10,000 testing images

---

## Model Architecture

```
Input (3×32×32)

↓

Conv 3×3 (64)

↓

Residual Block ×2 (64)

↓

Residual Block ×2 (128)

↓

Residual Block ×2 (256)

↓

Residual Block ×2 (512)

↓

Adaptive Average Pooling

↓

Fully Connected (10)

↓

Softmax (CrossEntropyLoss)
```

---

## Data Augmentation

Training augmentation includes:

- Random Crop
- Random Horizontal Flip
- Color Jitter
- Random Gaussian Noise (50% probability)

Testing uses only normalization.

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning Rate | 1e-4 |
| Weight Decay | 1e-5 |
| Batch Size | 32 |
| Epochs | 19 |
| Loss | CrossEntropyLoss |

---

## Learning Rate Scheduler Experiments

Two learning rate schedulers were tested:

- **ReduceLROnPlateau**
- **CosineAnnealingLR**

Both schedulers produced **very similar final performance** on this experiment. While their learning rate curves differ, the final validation accuracy and convergence behavior were nearly identical.

---

## TensorBoard

Training metrics were tracked using TensorBoard, including:

- Training Loss
- Average Training Loss
- Validation Accuracy
- Learning Rate

### Training Curves

#### Loss 

<p align="center">
<img src="images/avg_train_loss.png" width="800">
</p>

#### Accuracy

<p align="center">
<img src="images/test_ac.png" width="800">
</p>

---

## Results

The model successfully learns CIFAR-10 using a custom implementation of ResNet-18 with residual connections.

Key observations:

- Residual blocks improve optimization compared to plain CNNs.
- Gaussian noise acts as an additional regularization technique.
- AdamW provides stable convergence.
- **ReduceLROnPlateau** and **CosineAnnealingLR** achieved nearly identical results in this setup.

---

## Running the Project

Install the dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

- You can now run the **resnet18.ipynb**

Launch TensorBoard:

```bash
tensorboard --logdir Logs
```

Then open:

```
http://localhost:6006
```

---

## Future Improvements

- Label Smoothing
- MixUp / CutMix
- Stochastic Depth
- EMA (Exponential Moving Average)
- Automatic Mixed Precision (AMP)
- Early Stopping
- Better hyperparameter tuning

---

## Technologies

- Python
- Notebook
- PyTorch
- TorchVision
- TensorBoard

---

## License

This project is available for educational purposes.