# Logistic Regression from Scratch

## Overview

This project implements **Logistic Regression from scratch using Python and NumPy**, without relying on machine learning libraries such as Scikit-learn.

Logistic Regression is a supervised machine learning algorithm used for classification problems. It predicts the probability of an observation belonging to a particular class.

## Concepts Covered

- Binary Classification
- Sigmoid Activation Function
- Probability Prediction
- Decision Boundary and Classification Threshold
- Binary Cross-Entropy (Log Loss)
- Gradient Descent
- Weight and Bias Updates
- NumPy Vectorization
- Model Predictions and Accuracy
- Data Visualization using Matplotlib

## Dataset

A simple student performance dataset is used to understand binary classification.

The objective is to predict whether a student passes or fails based on study hours.

| Study Hours | Result |
|---|---|
| 1 | Fail (0) |
| 2 | Fail (0) |
| 3 | Fail (0) |
| 4 | Pass (1) |
| 5 | Pass (1) |
| 6 | Pass (1) |

## Technologies Used

- Python
- NumPy
- Matplotlib

## Implementation

The model is implemented step by step:

1. Initialize weights and bias.
2. Calculate the weighted sum using `z = wx + b`.
3. Apply the Sigmoid function to generate predicted probabilities.
4. Calculate Binary Cross-Entropy (Log Loss).
5. Calculate gradients for weights and bias.
6. Update parameters using Gradient Descent.
7. Repeat the training process.
8. Generate final class predictions using a classification threshold.
9. Visualize predictions using Matplotlib.

## Visualization

The project includes a Logistic Regression visualization showing:

- Study hours on the X-axis.
- Predicted probability on the Y-axis.
- Sigmoid probability curve.
- Actual observations.
- Decision boundary at probability 0.5.

## Project Structure

```text
03_Logistic_Regression/
│
├── logistic_regression.py
└── README.md
```

## Learning Objective

The objective is to understand the internal working of Logistic Regression and learn how classification algorithms can be implemented from scratch using NumPy.

## Key Takeaways

- Understanding binary classification.
- Converting weighted sums into probabilities using Sigmoid.
- Measuring prediction errors using Log Loss.
- Optimizing model parameters using Gradient Descent.
- Visualizing classification results.

## Future Improvements

- Experiment with real-world classification datasets.
- Support multiple input features.
- Evaluate models using precision, recall, F1-score and confusion matrix.
- Compare the implementation with Scikit-learn.
