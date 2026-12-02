# Real-World Linear Regression Using NumPy

## 1. Project Overview

This project implements Simple Linear Regression from scratch using Python and NumPy.

The objective is to predict students' final mathematics grades using their second-period grades from the UCI Student Performance Dataset.

Unlike using a ready-made ML model, the model training and prediction process is implemented manually using Gradient Descent.

## 2. Dataset

- **Dataset:** Student Performance Dataset
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance)
- **File:** `student-mat.csv`
- **Records:** 395 students
- **Input Feature (X):** G2 – Second-period mathematics grade
- **Target Variable (Y):** G3 – Final mathematics grade

Grades range from 0 to 20.

## 3. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn (only for train-test splitting)

## 4. Project Workflow

1. Loaded the dataset using Pandas.
2. Performed Exploratory Data Analysis (EDA).
3. Checked dataset shape, statistical information and missing values.
4. Analysed the correlation between G2 and G3.
5. Selected G2 as the input feature and G3 as the target.
6. Split the dataset into 80% training data and 20% testing data.
7. Initialized weight, bias, learning rate and iterations.
8. Implemented Linear Regression using Batch Gradient Descent.
9. Generated predictions using the test dataset.
10. Evaluated the model using MSE, RMSE and R² Score.
11. Visualized actual grades against predicted grades.

## 5. Linear Regression Model

The prediction equation is:

`y_pred = weight * x + bias`

The model learns weight and bias by minimizing Mean Squared Error using Gradient Descent.

### Gradient Descent

The weight and bias are updated using:

`weight = weight - learning_rate * dw`

`bias = bias - learning_rate * db`

The model was trained for 1000 iterations using Batch Gradient Descent.

## 6. Model Evaluation

The model was evaluated on the unseen test dataset.

| Evaluation Metric | Result |
|---|---:|
| Final Weight | 1.0038 |
| Final Bias | -0.2281 |
| Test MSE | 4.24 |
| Test RMSE | 2.06 |
| Test R² Score | 0.79 |

### Interpretation

- **MSE:** Measures the average squared prediction error.
- **RMSE:** Approximately 2.06 grade points.
- **R² Score:** The model explains approximately 79% of the variation in final grades in the test dataset.

## 7. Visualization

An Actual vs Predicted Grades scatter plot was created using Matplotlib.

- X-axis represents actual grades.
- Y-axis represents predicted grades.
- The diagonal reference line represents perfect predictions.
- Points closer to the diagonal line indicate more accurate predictions.

## 8. Key Learnings

- Working with a real-world dataset.
- Exploratory Data Analysis.
- Feature selection and correlation analysis.
- Training and testing data.
- Implementing Gradient Descent using NumPy.
- Evaluating regression models.
- Visualizing model predictions.

## 9. Future Improvements

- Implement Multiple Linear Regression.
- Experiment with feature scaling.
- Try different learning rates and iteration counts.
- Explore additional student attributes.
- Compare model performance using different feature combinations.