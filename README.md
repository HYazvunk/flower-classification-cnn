# Flower Classification with CNN

A deep learning project for classifying flower images using Convolutional Neural Networks (CNN) built with TensorFlow and Keras.

## Overview

This project implements a CNN-based image classification model to identify different types of flowers from the TensorFlow Flowers dataset. The model uses data augmentation techniques and modern deep learning practices to achieve high accuracy in flower species recognition.

## Features

- **Data Augmentation**: Random flipping, brightness adjustment, contrast modification, and random cropping for robust training
- **Deep CNN Architecture**: Multi-layer convolutional neural network with dropout regularization
- **Performance Monitoring**: Real-time tracking of accuracy and loss metrics
- **Model Optimization**: Early stopping, learning rate reduction, and automatic best model checkpointing
- **Visualization**: Training history plots and sample image display

## Dataset

The project uses the [TensorFlow Flowers dataset](https://www.tensorflow.org/datasets/catalog/tf_flowers), which contains:
- 5 flower classes
- RGB images (224x224 pixels)
- 80/20 train-validation split

## Model Architecture

```
Input Layer (180x180x3)
    ↓
Conv2D (32 filters, 3x3) + ReLU
    ↓
MaxPooling2D (2x2)
    ↓
Conv2D (64 filters, 3x3) + ReLU
    ↓
MaxPooling2D (2x2)
    ↓
Conv2D (128 filters, 3x3) + ReLU
    ↓
MaxPooling2D (2x2)
    ↓
Flatten
    ↓
Dense (128 units) + ReLU
    ↓
Dropout (0.5)
    ↓
Dense (5 units) + Softmax
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/HYazvunk/flower-classification-cnn.git
cd flower-classification-cnn
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

Run the training script:
```bash
python cnn.py
```

The script will:
1. Load and prepare the TensorFlow Flowers dataset
2. Display sample images from the dataset
3. Train the CNN model with data augmentation
4. Save the best model to `best_model.h5`
5. Display training accuracy and loss plots

## Training Configuration

The following parameters can be adjusted in the script:

- **Image Size**: 180x180 pixels
- **Batch Size**: 32
- **Epochs**: 10 (with early stopping)
- **Learning Rate**: 0.001
- **Optimizer**: Adam

## Model Performance

The model uses several techniques to improve performance:

- **Early Stopping**: Stops training if validation loss doesn't improve for 3 epochs
- **Learning Rate Reduction**: Reduces learning rate by 20% if validation loss plateaus for 2 epochs
- **Dropout**: 50% dropout rate to prevent overfitting
- **Data Augmentation**: Enhances model generalization

## Requirements

- Python 3.7+
- TensorFlow 2.x
- TensorFlow Datasets
- Matplotlib
- NumPy

See `requirements.txt` for complete dependencies.

## Results

The model generates visualizations showing:
- Training and validation accuracy over epochs
- Training and validation loss over epochs

## License

This project is open source and available under the MIT License.

## Acknowledgments

- TensorFlow team for the Flowers dataset
- Keras documentation and community

## Author

HYazvunk

---

**Note**: Training time may vary depending on your hardware. GPU acceleration is recommended for faster training.
