# KNN Classification From Scratch

## Overview
This project implements the K-Nearest Neighbors (KNN) classification algorithm using Python and NumPy.

The model predicts whether a student will Pass or Fail based on two features:
- Study Hours
- Attendance

This project focuses on understanding how KNN works internally rather than using a pre-built KNN classifier.

## Dataset
A small synthetic dataset (`student_knn.csv`) containing 20 student records is used.

| Feature | Description |
|---|---|
| Study_Hours | Number of hours studied |
| Attendance | Student attendance percentage |
| Result | 0 = Fail, 1 = Pass |

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn (for train-test splitting)

## Concepts Implemented

1. **Data Loading:** Loading the dataset using Pandas.
2. **Train-Test Split:** Splitting the dataset into 80% training data and 20% testing data.
3. **Feature Scaling:** Applying Min-Max normalization to bring features into a similar range.
4. **Euclidean Distance:** Calculating the distance between students.
5. **Finding Nearest Neighbors:** Using `np.argsort()` to identify the K closest training samples.
6. **Majority Voting:** Predicting the class based on the most frequent label among the nearest neighbors.
7. **Model Evaluation:** Comparing predicted results with actual results and calculating accuracy.

## How KNN Works

1. Choose the value of K.
2. Calculate the Euclidean distance between a test sample and all training samples.
3. Sort the distances in ascending order.
4. Select the K nearest neighbors.
5. Use majority voting to predict the class.

### Euclidean Distance Formula

\[
d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
\]

## Project Structure

```text
06_KNN_Classification/
│
├── student_knn.csv
├── KNN_Classification.py
└── README.md
```

## How to Run

1. Clone the repository.
2. Navigate to the project folder.
3. Install the required libraries.
4. Run the Python file.

```bash
pip install numpy pandas matplotlib scikit-learn
python KNN_Classification.py
```

## Learning Outcomes

- Understood the working of KNN classification.
- Implemented Euclidean distance manually using NumPy.
- Learned how feature scaling affects distance-based algorithms.
- Implemented nearest-neighbor selection and majority voting.
- Evaluated predictions using accuracy.

## Note

This project is part of my Machine Learning From Scratch learning journey. The KNN algorithm is implemented manually using NumPy to understand its internal working.
