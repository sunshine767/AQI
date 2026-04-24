import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
# data loading
train = pd.read_csv("Train.csv")
test = pd.read_csv("Test.csv")

X_train = train.iloc[:, :-1]
y_train = train.iloc[:, -1]
# object of model
model = LinearRegression()
# Training
model.fit(X_train, y_train)
# output
predictions = model.predict(test)


output = pd.DataFrame(predictions, columns=["Predicted_AQI"])
output.to_csv("output.csv", index=False)


print("Done! Predictions saved in output.csv")