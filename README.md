# Diabetes Prediction with Machine Learning

This project aims to build a machine learning pipeline to predict diabetes using a dataset obtained from HuggingFace Datasets.

## Dataset

- Source: [HuggingFace - marianeft/diabetes_prediction_dataset](https://huggingface.co/datasets/marianeft/diabetes_prediction_dataset)
- Size: 100,000 records
- Target variable: `diabetes` (0: No, 1: Yes)
- Class distribution:
  - 0 → 91,500
  - 1 → 8,500 (imbalanced)

## Workflow

1. **Data Loading**  
   Loaded from HuggingFace using `datasets` library.

2. **Exploratory Data Analysis (EDA)**  
   - Missing values check  
   - Data type conversion  
   - Class imbalance visualization

3. **Preprocessing**  
   - One-hot encoding for categorical features  
   - Normalization (optional)  
   - Train-test split

4. **Class Imbalance Handling**  
   - Used `SMOTETomek` to balance the dataset

5. **Modeling**  
   Trained and evaluated the following models:
   - K-Nearest Neighbors (KNN)
   - Random Forest (for feature importance)

6. **Evaluation**  
   - Accuracy, Precision, Recall, F1-Score
   - Confusion Matrix
   - ROC-AUC Curve
   - Learning Curve

7. **Model Saving**  
   Models were saved using `joblib` for later reuse.

8. **Feature Importance**  
   Computed using `RandomForestClassifier.feature_importances_`

## Installation

pip install -r requirements.txt
