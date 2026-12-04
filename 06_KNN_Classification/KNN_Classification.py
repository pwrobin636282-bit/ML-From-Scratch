import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

df=pd.read_csv("student_knn.csv")
x = df[["Study_Hours","Attendance"]].values.astype(float)
y = df["Result"].values.astype(int)
x_train,x_test,y_train,y_test = train_test_split(
    x,y,test_size=0.2, random_state=42
)
x_train_min = np.min(x_train,axis=0)
x_train_max = np.max(x_train,axis=0)
x_trained_scaled = ((x_train-x_train_min)/(x_train_max-x_train_min))
x_test_scaled = (x_test-x_train_min)/(x_train_max-x_train_min)
'''print(x_scaled_new)
print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)
print(df.head())
print(df.shape)
print(df.describe)
print(df.info())
print(df.isnull().sum())'''
#KNN
y_pred = []
k=3


for test_student in x_test_scaled:
    distances = []
    for train_student in range (len(x_trained_scaled)):
        seu = test_student - x_trained_scaled[train_student]
        sis = np.square(seu)
        suiii = np.sum(sis)
        d = np.sqrt(suiii)
        distances.append(d)

    indices = np.argsort(distances)
    nearest_indices = indices[:k]
    nearest_labels = y_train[nearest_indices]
    ones = np.count_nonzero(nearest_labels==1)
    zeros=np.count_nonzero(nearest_labels==0)
    if(ones>zeros):
        prediction = 1
    elif(ones==zeros):
        prediction = 0
    else:
        prediction = 0
    y_pred.append(prediction)
y_pred = np.array(y_pred)
print("Predicted Results:", y_pred)
print("Actual Results:", y_test)
#testing
