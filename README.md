# 🩸 White Blood Cell Classification

A deep learning project for automatic classification of white blood cells using Convolutional Neural Networks (CNN) with an interactive Streamlit web interface.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Results](#results)
- [Technologies Used](#technologies-used)
- [Authors](#authors)
- [License](#license)

## 🔍 Overview

This project implements a custom Convolutional Neural Network (CNN) for classifying white blood cells into five distinct categories. The system includes both a Jupyter notebook for training and a Streamlit web application for real-time inference.

### Supported Cell Types

1. **Basophil** - Immune cells with coarse granules
2. **Eosinophil** - Cells with acidophilic granules
3. **Lymphocyte** - Small immune cells
4. **Monocyte** - Larger immune cells
5. **Neutrophil** - Most abundant white blood cells

## ✨ Features

- Custom CNN architecture optimized for WBC classification
- Interactive web interface built with Streamlit
- Real-time image classification with confidence scores
- Probability distribution visualization for all classes
- Support for multiple image formats (JPG, JPEG, PNG, BMP)
- Data augmentation for improved model robustness
- Model checkpointing for best performing weights
- Comprehensive training pipeline in Jupyter notebook

## 📊 Dataset

The project uses the [White Blood Cells Dataset](https://www.kaggle.com/datasets/masoudnickparvar/white-blood-cells-dataset) from Kaggle.

### Dataset Structure

```
├── Train/
│   ├── Basophil/
│   ├── Eosinophil/
│   ├── Lymphocyte/
│   ├── Monocyte/
│   └── Neutrophil/
├── Test-A/
│   ├── Basophil/
│   ├── Eosinophil/
│   ├── Lymphocyte/
│   ├── Monocyte/
│   └── Neutrophil/
└── Test-B/
    ├── Lymphocyte/
    └── Neutrophil/
```

## 🏗️ Model Architecture

### Custom CNN

The model consists of:

- **4 Convolutional Blocks**, each containing:
  - Conv2D layer with ReLU activation
  - Batch Normalization
  - MaxPooling (2x2)

- **Feature Extraction Layers:**
  - Block 1: 3 → 32 channels (128×128 → 64×64)
  - Block 2: 32 → 64 channels (64×64 → 32×32)
  - Block 3: 64 → 128 channels (32×32 → 16×16)
  - Block 4: 128 → 256 channels (16×16 → 8×8)

- **Classification Head:**
  - Flatten layer
  - Dropout (0.5)
  - Fully Connected: 16,384 → 512
  - ReLU activation
  - Fully Connected: 512 → 5 (output classes)

### Training Configuration

- **Input Size:** 128×128 pixels
- **Batch Size:** 64
- **Learning Rate:** 0.001
- **Optimizer:** Adam
- **Loss Function:** CrossEntropyLoss
- **Normalization:** ImageNet mean and std
- **Data Augmentation:** AutoAugment with ImageNet policy

## 🚀 Installation

### Prerequisites

- Python 3.11 or higher
- pip or uv package manager

### Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd ITPR
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment:**
   
   On Windows:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
   
   On macOS/Linux:
   ```bash
   source .venv/bin/activate
   ```

4. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   
   Or using uv:
   ```bash
   uv pip install -r requirements.txt
   ```

### Kaggle API Setup (for dataset download)

1. Create a Kaggle account and generate API credentials
2. Place your `kaggle.json` file in the project root
3. Follow the notebook instructions to download the dataset

## 💻 Usage

### Training the Model

1. Open the Jupyter notebook:
   ```bash
   jupyter notebook WBC_Model_Baseline.ipynb
   ```

2. Follow the cells sequentially to:
   - Set up Kaggle API
   - Download the dataset
   - Train the model
   - Evaluate performance
   - Save the best model weights

### Running the Streamlit Application

1. Ensure `best_wbc_model.pt` is in the project root directory

2. Launch the Streamlit app:
   ```bash
   streamlit run main.py
   ```

3. Open your browser and navigate to the provided URL (typically `http://localhost:8501`)

4. Upload an image of a white blood cell and get instant classification results

### Using the Web Interface

1. **Upload Image:** Click on the file uploader and select an image
2. **View Results:** See the predicted class, confidence score, and probability distribution
3. **Analyze Probabilities:** Check the detailed breakdown of all class probabilities

## 📁 Project Structure

```
ITPR/
├── main.py                      # Streamlit web application
├── WBC_Model_Baseline.ipynb     # Training notebook
├── best_wbc_model.pt            # Pre-trained model weights
├── requirements.txt             # Python dependencies
├── pyproject.toml              # Project configuration
├── kaggle.json                 # Kaggle API credentials
├── README.md                   # Project documentation
├── Train/                      # Training dataset
│   ├── Basophil/
│   ├── Eosinophil/
│   ├── Lymphocyte/
│   ├── Monocyte/
│   └── Neutrophil/
├── Test-A/                     # Test dataset A
└── Test-B/                     # Test dataset B
```

## 📈 Results

The model achieves strong performance on the white blood cell classification task. Detailed metrics including accuracy, precision, recall, and F1-score for each class can be found in the training notebook.

### Key Metrics

- **Input Resolution:** 128×128 RGB
- **Number of Classes:** 5
- **Model Parameters:** ~16M
- **Inference Device:** CPU/GPU compatible

## 🛠️ Technologies Used

### Core Frameworks
- **PyTorch** (≥2.9.1) - Deep learning framework
- **TorchVision** (≥0.24.1) - Computer vision utilities
- **Streamlit** (≥1.28.0) - Web application framework

### Data Processing
- **Pillow** (≥10.0.0) - Image processing
- **NumPy** (≥1.24.0) - Numerical computing
- **Pandas** (≥2.3.3) - Data manipulation

### Visualization
- **Matplotlib** (≥3.10.8) - Plotting library
- **Seaborn** (≥0.13.2) - Statistical visualization

### Development Tools
- Jupyter Notebook - Interactive development
- Kaggle API - Dataset management

## 👥 Authors

- **Trác Văn Ngọc Phúc** - Student ID: 23110057
- **Hoàng Đức Tuấn** - Student ID: 23110069

## 📄 License

This project is developed for educational purposes as part of the ITPR course (HKI 2025-2026).

---

## 🙏 Acknowledgments

- Dataset provided by [Masoud Nickparvar](https://www.kaggle.com/datasets/masoudnickparvar/white-blood-cells-dataset) on Kaggle
- PyTorch team for the excellent deep learning framework
- Streamlit for the intuitive web framework

## 📞 Contact

For questions or issues, please contact the authors through their student emails or create an issue in the repository.

---

**Note:** Make sure to download the dataset and train the model before running the Streamlit application, or ensure that `best_wbc_model.pt` is present in the project directory.
