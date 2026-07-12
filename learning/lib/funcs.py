import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def reLU(x):
    return max(0, x)

def linear_regression(m, x, b):
    return m * x + b

def mean_sq_err(p, actual):
    errors = p - actual
    errors_sq = errors ** 2
    return np.mean(errors_sq)

def predict_probability(m, x, b):
    z = linear_regression(m, x, b)
    return sigmoid(z)