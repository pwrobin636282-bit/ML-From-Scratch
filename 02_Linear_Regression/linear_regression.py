import numpy as np

study_hrs = np.array([1,2,3,4,5])
marks = np.array([20,30,40,50,60])

weight = 8.0
bias = 8.0

alpha = 0.01
for j in range (1000):
    predictions = []
    for i in study_hrs:
        y1=bias+(weight*i)
        predictions.append(y1)
#loss function
    diff=np.array(predictions)-marks
    diff1=np.square(diff)
    MSE = np.mean(diff1)
    
#gradient
    twice = diff*study_hrs
    dw= 2*np.mean(twice)
    db = 2*np.mean(diff)
#new weight and bias
    w_new = weight - alpha*(dw)
    b_new = bias - alpha*(db)
    weight=w_new
    bias=b_new
#output
print("MSE:",MSE)
print("Weight gradient:", dw)
print("Bias gradient:", db)
print("Updated weight:", weight)
print("Updated bias:", bias)

#test with the new data
new_study = 6
predicted = weight*new_study+bias
print(predicted)