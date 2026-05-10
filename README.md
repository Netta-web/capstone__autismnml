# Machine Learning Approaches for Emotion Recognition
### An Empirical Study with Applications to Behavioral Screening

This repository contains the code and documentation for an undergraduate Computer Science thesis comparing traditional machine learning and deep learning approaches to facial emotion recognition (FER), with a focus on behavioral screening and autism spectrum disorder (ASD) assessment contexts.

---

## Project Overview

Six models are trained and evaluated on a curated, balanced dataset of 1,425 facial images across six emotion categories (Neutral, Anger, Fear, Joy, Sadness, Surprise):

**Traditional ML (HOG features)**
- Logistic Regression
- Support Vector Machine (RBF kernel)
- Random Forest

**Deep Learning (Transfer Learning)**
- ResNet50
- EfficientNetB0
- MobileNetV2

Models are compared across accuracy, F1-macro, and F1-weighted scores on held-out test sets. Confusion matrix analysis is used to identify systematic misclassification patterns relevant to behavioral screening.

---

## Repository Structure

```
├── capstone_classicmodels.ipynb  # Traditional ML models (Logistic Regression, SVM, Random Forest) with HOG features
├── capstone_cnnmodels.ipynb      # Deep Learning models (ResNet50, EfficientNetB0, MobileNetV2) with transfer learning
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- Node.js 16+ *(only needed to regenerate the thesis document)*

### Install Python dependencies

Install the required libraries using pip:

```bash
pip install torch torchvision scikit-learn opencv-python scikit-image matplotlib seaborn numpy pandas tensorflow
```

Key libraries: `torch`, `torchvision`, `scikit-learn`, `opencv-python`, `scikit-image`, `matplotlib`, `seaborn`, `numpy`, `pandas`, `tensorflow`

### Install Node.js dependencies *(optional — thesis doc only)*

```bash
npm install docx
```

---

## Dataset

The dataset is not included in this repository. It was assembled from publicly available facial image resources and contains 1,425 images across six emotion classes, balanced at approximately 237 images per class.

To replicate the study:
1. Source facial emotion images from publicly available datasets (e.g., CK+, AffectNet, or similar).
2. Organise images into subdirectories by emotion label.
3. Place the data under `data/` following the structure above.

---

## Running the Models

**Traditional models (HOG + classifiers):**
Open and run `capstone_classicmodels.ipynb` in Jupyter Notebook or JupyterLab.

**CNN models (transfer learning):**
Open and run `capstone_cnnmodels.ipynb` in Jupyter Notebook or JupyterLab.

To run programmatically, you can convert the notebooks to Python scripts using:

```bash
jupyter nbconvert --to script capstone_classicmodels.ipynb
jupyter nbconvert --to script capstone_cnnmodels.ipynb
```

Then execute the generated .py files.
---

## Key Results

| Model | Test Accuracy | F1-Macro |
|---|---|---|
| Logistic Regression | ~46% | ~0.45 |
| SVM (RBF) | ~48% | ~0.47 |
| Random Forest | ~45% | ~0.44 |
| ResNet50 | 51.40% | 0.513 |
| **EfficientNetB0** | **62.62%** | **0.623** |
| MobileNetV2 | 20.56% | 0.133 |

EfficientNetB0 achieves the best overall performance and the most favourable efficiency–accuracy trade-off among all models tested.

---

## Citation

If you reference this work, please cite it as:

```
[Author]. (2026). Machine Learning Approaches for Emotion Recognition:
An Empirical Study with Applications to Behavioral Screening.
Undergraduate thesis, Department of Computer Science and Information Systems.
```

---

## License

This project is submitted as an academic thesis. Please contact the author before reusing any part of the code or written content.
