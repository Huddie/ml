import numpy as np

class Grad(np.ndarray):
    """A value that carries its own gradient alongside it. Always array-backed —
    a scalar value (like a loss) just ends up as a 0-d array, which behaves like
    a float everywhere it's used (arithmetic, comparisons, float())."""

    def __new__(cls, value, grad_value):
        obj = np.asarray(value, dtype=float).view(cls)
        obj._grad = grad_value
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self._grad = getattr(obj, "_grad", None)

    def grad(self):
        return self._grad

def grad(x):
    return x.grad()

class Model:
    def predict(self):
        ...

class LossFn:
    def measure(self):
        ...

class Optimizer:
    def optimize(self):
        ...

class TrainingLoop:
    def __init__(self, model, loss_fn, optimizer):
        self._model: Model = model
        self._loss_fn: LossFn = loss_fn
        self._optimizer: Optimizer = optimizer

    def run(self, iterations=10, **kwargs):
        params = kwargs
        states = []
        for i in range(iterations):
            iteration = {
                "iteration": i,
                **params
            }
            p = self._model.predict(**iteration)
            iteration["prediction"] = p

            l = self._loss_fn.measure(**iteration)
            iteration["loss"] = l

            params = self._optimizer.optimize(**iteration)
            states.append(iteration)
        return states[-1]


## ---

class LinearRegressionModel(Model):
    def predict(self, X, m, b, **kwargs):
        prediction = m * X + b
        # d(prediction)/dm = X, d(prediction)/db = 1, per sample
        return Grad(prediction, {"m": X, "b": np.ones_like(X, dtype=float)})

class MSE(LossFn):
    def measure(self, prediction, y, **kwargs):
        errors = prediction - y
        loss_value = np.mean(errors ** 2)
        loss_gradient = 2 * errors / len(y)  # d(loss)/d(prediction), per sample
        return Grad(loss_value, loss_gradient)

class GradientDecent(Optimizer):
    def __init__(self, lr=1e-9):
        self._lr = lr

    def optimize(self, X, y, m, b, loss, prediction, **kwargs):
        loss_gradient = grad(loss)
        model_gradient = grad(prediction)
        grad_m = np.sum(loss_gradient * model_gradient["m"])
        grad_b = np.sum(loss_gradient * model_gradient["b"])
        return {
            "X": X,
            "y": y,
            "m": m - self._lr * grad_m,
            "b": b - self._lr * grad_b,
        }

## ---

lrm = LinearRegressionModel()
mse = MSE()
gradd = GradientDecent()

tl = TrainingLoop(lrm, mse, gradd)

X = np.array([
    900, 1200, 1500, 1800, 2200, 2600
])

y = np.array([
    180000, 230000, 275000, 330000, 410000, 495000
])

out = tl.run(iterations=1000, X=X, y=y, m=0.0, b=0.0)


import matplotlib.pyplot as plt
plt.scatter(X, y, label="Actual")

plt.plot(X, lrm.predict(X=X, m=out["m"], b=out["b"]), color="green", label=f"Best Prediction")

plt.xlabel("Square Feet")
plt.ylabel("House Price")
plt.title("Linear Regression")

plt.legend()

plt.show()