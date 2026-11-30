
# Linear Regression From Scratch

## Overview

This project implements Simple Linear Regression from scratch using Python and NumPy.

The model predicts student marks based on the number of study hours.

## Dataset

| Study Hours | Marks |
|---|---|
| 1 | 20 |
| 2 | 30 |
| 3 | 40 |
| 4 | 50 |
| 5 | 60 |

## Concepts Implemented

- Linear Regression
- Weight and Bias
- Prediction
- Residuals
- Mean Squared Error (MSE)
- Gradient Calculation
- Gradient Descent
- Learning Rate
- Model Training
- Prediction on New Data

## Implementation Details

- Language: Python
- Library: NumPy
- Optimization: Gradient Descent
- Training Iterations: 1000

## Model Equation

y_pred = weight * x + bias

## Results

The model learns weight and bias through Gradient Descent.

It is tested using a new input of 6 study hours.

The expected prediction is approximately 70 marks.

## How to Run

1. Install NumPy:

   pip install numpy

2. Run the program:

   python linear_regression.py

## Learning Objective

To understand how Linear Regression works internally
and implement its training process without using
Scikit-learn.
