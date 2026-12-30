# Breast Cancer Classification Using a Neural Network

**Author:** Rohit Pulliwar

## Results
Test accuracy 97.4% (111 of 114). Malignant recall 95.2%, precision 97.6%.

## Run
```
pip install -r requirements.txt
python main.py
```

## Files
- `main.py`, `notebook.ipynb`: code
- `images/`: graphs
- `.pptx`, `.docx`: presentation and report

## Problem Statement
- Tumours must be identified as benign or malignant
- A model can support, not replace, a doctor's diagnosis

## Objectives
- Classify tumours from cell measurements
- Reach over 90% accuracy
- Evaluate with precision, recall, F1 and confusion matrix

## Dataset
- Breast Cancer Wisconsin (from scikit-learn)
- 569 samples, 30 numeric features
- 357 benign, 212 malignant; no missing values

## Methodology
- Stratified 80/20 train-test split
- Standardisation fitted on training data only
- 10% of training data used for validation

## Model Architecture
- Input: 30 features
- Hidden layer: 20 neurons, ReLU
- Output: 2 neurons, softmax
- Adam optimiser, cross-entropy loss, 30 epochs

## Implementation
- Python, TensorFlow/Keras, scikit-learn
- Load, scale, train, evaluate, predict

