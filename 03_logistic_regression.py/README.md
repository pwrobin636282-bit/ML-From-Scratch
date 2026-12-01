# Logistic Regression from Scratch

## Overview

This project implements **Logistic Regression from scratch using Python and NumPy**, without using machine learning libraries such as Scikit-learn.

Logistic Regression is a supervised machine learning algorithm mainly used for classification problems. It predicts the probability of an observation belonging to a particular class.

## Concepts Covered

- Introduction to Logistic Regression
- Binary Classification
- Sigmoid Activation Function
- Decision Boundary and Classification Threshold
- Binary Cross-Entropy (Log Loss)
- Gradient Descent
- Weight and Bias Updates
- Model Predictions and Accuracy

## Dataset

A simple student performance dataset is used to predict whether a student passes or fails based on study hours.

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

## Implementation

The model is implemented step by step:

1. Initialize weights and bias.
2. Calculate the weighted sum using `z = wx + b`.
3. Apply the Sigmoid function to obtain probabilities.
4. Calculate Binary Cross-Entropy loss.
5. Calculate gradients for weights and bias.
6. Update parameters using Gradient Descent.
7. Repeat the training process.
8. Generate final class predictions.
9. Evaluate model accuracy.

## Project Structure

```text
03_Logistic_Regression/
│
├── logistic_regression.py
└── README.md
```

## Learning Objective

The objective is to understand how Logistic Regression works internally and develop the ability to implement machine learning algorithms from scratch using NumPy.

## Key Takeaway

This project builds a practical understanding of binary classification, probability prediction, loss functions, and optimization through Gradient Descent.
