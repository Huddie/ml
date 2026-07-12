import numpy as np
from functools import partial
from lib.funcs import linear_regression, mean_sq_err

X = np.array([
    900, 1200, 1500, 1800, 2200, 2600
])

Y = np.array([
    180000, 230000, 275000, 330000, 410000, 495000
])

lr = partial(linear_regression, b=Y[0], x=X)
mse = partial(mean_sq_err, actual=Y)

m = 200
while True:
    current = mse(lr(m=m))
    right = mse(lr(m=m + 1))
    left = mse(lr(m=m - 1))

    if right < current:
        m += 1
    elif left < current:
        m -= 1
    else:
        break

import matplotlib.pyplot as plt
plt.scatter(X, Y, label="Actual")

plt.plot(X, lr(m=m), color="green", label=f"Best Prediction")

plt.xlabel("Square Feet")
plt.ylabel("House Price")
plt.title("Linear Regression")

plt.legend()

plt.show()