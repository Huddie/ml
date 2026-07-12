import numpy as np
from lib.funcs import linear_regression

X = np.array([
    900, 1200, 1500, 1800, 2200, 2600
])

Y = np.array([
    180000, 230000, 275000, 330000, 410000, 495000
])

def predict(model, **kwargs):
    return model(**kwargs)


def mse(p):
    actual = Y
    errors = p - actual
    errors_sq = errors ** 2
    return np.mean(errors_sq)

m = 200
b = 10000

prediction = predict(linear_regression, m=m, b=b, x=X)

print(prediction)
print(Y)

actual = Y
errors = prediction - actual

print(mse(prediction))

predictions = [
    predict(linear_regression, m=slope, b=intercept, x=X)
    for slope in [100, 150, 175, 200, 225, 250, 300]
        for intercept in [0, 10000, 25000, 50000, 75000]
]

mses = [mse(p) for p in predictions]

idx = np.argmin(mses)

best_prediction = predictions[idx]

import matplotlib.pyplot as plt
plt.scatter(X, Y, label="Actual")

for i, pred in enumerate(predictions):
    plt.plot(X, pred, color="red", label=f"Pre {i}")

plt.plot(X, best_prediction, color="green", label=f"Best Prediction")

plt.xlabel("Square Feet")
plt.ylabel("House Price")
plt.title("Linear Regression")

plt.legend()

plt.show()