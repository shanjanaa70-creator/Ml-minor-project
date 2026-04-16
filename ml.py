import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
df = yf.download("TCS.NS", start="2015-01-01", end="2024-01-01")

df = df[['Close']]
print(df.head())
df['Prediction'] = df['Close'].shift(-1)

X = np.array(df[['Close']])[:-1]
y = np.array(df['Prediction'])[:-1]
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = LinearRegression()
model.fit(x_train, y_train)
predictions = model.predict(x_test)
plt.figure(figsize=(10,5))
plt.plot(y_test, label="Actual")
plt.plot(predictions, label="Predicted")
plt.legend()
plt.show()
