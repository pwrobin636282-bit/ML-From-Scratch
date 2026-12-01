import numpy as np
import matplotlib.pyplot as plt

x = np.array([1,2,3,4,5,6])
y = np.array([0,0,0,1,1,1])

weight = 1.0
bias = -3.5
alpha = 0.01
for j in range(1000):
    z = weight*x+bias
    sigmoid = (1/(1+np.exp(-z)))
    loss = -(y*np.log(sigmoid)+(1-y)*np.log(1-sigmoid))
    diff = sigmoid-y
    dw = np.mean(diff*x)
    db = np.mean(diff)
    w_new = weight - alpha*dw
    b_new = bias - alpha*db
    weight = w_new
    bias = b_new
    print("The new weight is :",weight)
    print("The new bias is :",bias)
#graph
x_values = np.linspace(0,7,100)
plt.plot(x,sigmoid,label ="Sigmoid Curve")
plt.scatter(x,y,label = "Actual result")
plt.axhline(y=0.5, linestyle = "--", label ="Threshold = 0.5")
plt.xlabel("Study_Hours")
plt.ylabel("predicted")

plt.legend()
plt.grid()
plt.show()
#output
print("The new weight is :",weight)
