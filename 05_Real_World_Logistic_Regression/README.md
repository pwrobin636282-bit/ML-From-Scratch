# Real-World Logistic Regression From Scratch

## Overview
This project implements Logistic Regression from scratch using NumPy to predict whether a student will pass or fail based on their second-period grade (G2).

The model uses the Student Performance dataset and applies the concepts of Sigmoid Function, Binary Cross-Entropy Loss, and Gradient Descent.

## Dataset
- **Dataset:** Student Performance (Mathematics)
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance)
- **Input Feature (X):** G2 – Second-period grade
- **Target (Y):** Pass/Fail based on the final grade (G3)

### Target Transformation
- G3 >= 10 → Pass (1)
- G3 < 10 → Fail (0)

The original continuous grades are converted into binary labels to make this a classification problem.

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn (for train-test splitting)

## Implementation

The Logistic Regression model was implemented from scratch using NumPy.

### 1. Data Preprocessing
- Loaded the dataset using Pandas.
- Selected G2 as the input feature.
- Converted G3 into binary Pass/Fail labels.
- Split the dataset into training and testing sets (80:20).

### 2. Model Training
- Initialized weight and bias.
- Applied the Sigmoid Function to calculate probabilities.
- Used Binary Cross-Entropy (Log Loss) to calculate the error.
- Updated weight and bias using Gradient Descent.

### 3. Prediction
- Calculated the probability of passing.
- Applied a threshold of 0.5 to classify students.
- Probability >= 0.5 → Pass (1)
- Probability < 0.5 → Fail (0)

## Evaluation Metrics

The model was evaluated using:
- Accuracy
- Precision
- Recall
- F1-Score

### Current Results
- **Accuracy:** 65.82%
- **Precision:** 65.82%
- **Recall:** 98.11%
- **F1-Score:** 78.79%

These are the results from the current model run.

## Visualizations
- Actual student results vs predicted probabilities.
- Sigmoid curve.
- Decision threshold at 0.5.

## Key Learnings
- Understanding binary classification.
- Implementing Logistic Regression from scratch.
- Applying the Sigmoid Function.
- Understanding Binary Cross-Entropy Loss.
- Implementing Gradient Descent.
- Evaluating classification models using different metrics.

## Future Improvements
- Add a confusion matrix visualization.
- Experiment with additional input features.
- Improve model performance through feature selection and tuning.

## Author
Created as part of my **ML-From-Scratch** learning journey.