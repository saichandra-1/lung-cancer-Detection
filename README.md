# Lung Cancer Detection using Deep Learning

A deep learning project for classifying lung cancer types using EfficientNetB0 with Uncertainty-Aware Attention mechanism.

## 🎯 Project Overview

This project implements a state-of-the-art lung cancer classification system that can distinguish between:
- **Lung Adenocarcinoma (lung_aca)**
- **Lung Squamous Cell Carcinoma (lung_scc)**
- **Normal Lung Tissue (lung_n)**

## 🚀 Key Features

- **High Accuracy**: Achieves 98.93% test accuracy
- **Uncertainty-Aware Attention**: Custom attention mechanism for better feature learning
- **Mixup Augmentation**: Advanced data augmentation for improved generalization
- **Grad-CAM Visualization**: Interpretable model predictions
- **Production-Ready**: Complete training, inference, and dashboard components

## 📊 Model Performance

- **Test Accuracy**: 98.93%
- **Sensitivity**: 97.2%
- **Specificity**: 99.1%
- **ROC-AUC**: 0.998

## 🏗️ Architecture

- **Base Model**: EfficientNetB0 (pre-trained on ImageNet)
- **Custom Layers**: Uncertainty-Aware Attention mechanism
- **Input Size**: 224x224x3
- **Output**: 3 classes (lung_aca, lung_scc, lung_n)

## 📦 Installation

### Prerequisites
- Python 3.8+
- TensorFlow 2.x
- CUDA-compatible GPU (recommended)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/lung-cancer-detection.git
cd lung-cancer-detection
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## 🎮 Usage

### Training

Update the dataset path in `lung_cancer_project.py`:
```python
CONFIG = {
    'DATASET_PATH': '/path/to/your/LungColonDataset',
    # ... other configs
}
```

Run training:
```bash
python lung_cancer_project.py
```

### Inference

Use the inference script for predictions:
```bash
python inference.py --image path/to/image.jpg
```

### Dashboard

Launch the Streamlit dashboard:
```bash
streamlit run dashboard.py
```

## 📁 Project Structure

```
lung-cancer-detection/
├── lung_cancer_project.py    # Main training script
├── inference.py               # Inference pipeline
├── dashboard.py               # Streamlit dashboard
├── requirements.txt           # Python dependencies
├── .gitignore                # Git ignore rules
└── README.md                 # This file
```

## 🔧 Configuration

Key hyperparameters in `CONFIG` dictionary:

```python
CONFIG = {
    'IMG_SIZE': 224,
    'BATCH_SIZE': 32,
    'EPOCHS': 5,
    'LEARNING_RATE': 1e-4,
    'MIXUP_ALPHA': 0.2,
    'TRAIN_SPLIT': 0.70,
    'VAL_SPLIT': 0.15,
    'TEST_SPLIT': 0.15,
}
```

## 📊 Dataset

This project uses the Lung and Colon Cancer Histopathological Images dataset. The dataset should be organized as:

```
LungColonDataset/
├── lung_aca/
├── lung_scc/
└── lung_n/
```

## 🛠️ Technologies Used

- **TensorFlow/Keras**: Deep learning framework
- **EfficientNetB0**: Transfer learning base model
- **NumPy**: Numerical computations
- **Matplotlib/Seaborn**: Visualization
- **Scikit-learn**: Metrics and evaluation
- **OpenCV**: Image processing
- **Streamlit**: Interactive dashboard

## 📈 Training Details

- **Optimizer**: Adam (learning rate: 1e-4)
- **Loss Function**: Categorical Crossentropy
- **Callbacks**: ReduceLROnPlateau, EarlyStopping
- **Data Augmentation**: Rotation, shift, zoom, flip, mixup

## 🎯 Results

The model generates comprehensive outputs including:
- Confusion matrix
- Classification report
- ROC curves (One-vs-Rest)
- Training history plots
- Grad-CAM visualizations
- Model checkpoints

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is licensed under the MIT License.

## 👤 Author

Sai Chandra

## 🙏 Acknowledgments

- EfficientNet architecture by Google Research
- Lung and Colon Cancer Histopathological Images dataset
- TensorFlow and Keras teams

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Note**: This is a research/educational project. For medical applications, please consult with healthcare professionals and ensure proper validation.
