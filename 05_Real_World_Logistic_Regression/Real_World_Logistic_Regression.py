import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

df = pd.read_csv("DATASETS/student-mat.csv", sep=";")
x= np.array(df["G2"])
y = np.array(df["G3"] >= 10).astype(int)

x_train,x_test,y_train,y_test = train_test_split(
    x,y,test_size=0.2, random_state=42
)
#pandas function
print(df.head())
print(df.info())
print(df.describe)
print(df.shape)
print(df.isnull().sum())
weight= 0.0
bias = 0.0
alpha = 0.001
iterations=1000
for i in range(iterations):
    z=weight*x_train+bias
    sigmoid = 1/(1+np.exp(-z))
    loss = -np.mean(y_train*np.log(sigmoid)+(1-y_train)*np.log(1-sigmoid))
    error = sigmoid - y_train
    dw =(np.mean(error*x_train))
    db = np.mean(error)
    weight = weight - alpha*dw
    bias = bias - alpha*db
#testing data
z_test=weight*x_test+bias
y_prob=(1/(1+np.exp(-z_test)))
y_pred=(y_prob>=0.5).astype(int)
print(y_pred)
print(y_test)
#confusion matrix
TP = np.sum((y_test==1)&(y_pred==1))
TN = np.sum((y_test==1)&(y_pred==0))
FP = np.sum((y_test==0)&(y_pred==1))
FN = np.sum((y_test==0)&(y_pred==0))

confusion_matrix = np.array([
    [TP,FP],
    [FN,TN]
])

print("Confusion Matrix")
print(confusion_matrix)
#evaluation matrix
'''------------------------'''
Accuracy = ((TP+TN)/(TP+TN+FP+FN))*100
Precision = ((TP)/(TP+TN+FP+FN))*100
Recall = ((TP)/(TP+FN))*100
F1_Score = (((Precision*Recall)/(Precision+Recall))*2)
print("Precision:",Precision)
print("Accuracy:",Accuracy)
print("Recall:",Recall)
print("F1-Score:",F1_Score)
#plot graph
'''------------------------'''
x_values = np.linspace(x.min(),x.max(),79)
plt.figure(figsize=(8,5))
plt.scatter(x_test,y_test,label="Actual Results")
plt.plot(
    x_values,
    y_prob,
    color="red",
    label="Sigmoid Curve"
)
plt.axhline(y=0.5,linestyle='--',label="Decision Threshold")
plt.xlabel("Secong period Grade (G2)")
plt.ylabel("Probability of passing")
plt.title("Logistic Regression - Student Pass Prediction")

plt.legend()
plt.grid(True)
plt.show()