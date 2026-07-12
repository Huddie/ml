import numpy as np

# Basic ndarray construction
v = np.array(range(1,11))

assert v[0]  == 1
assert v[-1] == 10
assert v.shape[0] == 10
assert len(v.shape) == 1

# Element-Wise Ops

## Add
vp5  = v + 5

assert vp5[0]  == 6
assert vp5[-1] == 15

## Multiply
vt10 = v * 10

assert vt10[0]  == 10
assert vt10[-1] == 100

## Exponentiate
ve2 = v ** 2

assert ve2[0]  == 1
assert ve2[-1] == 100

# Stat funcs

## Mean
vm = v.mean()

assert vm == sum(v) / len(v)

## Std
vstd = v.std()

assert vstd == (sum((x - vm) ** 2 for x in v) / len(v)) ** 0.5

## Min
vmin = v.min()

assert vmin == 1

## Max
vmax = v.max()

assert vmax == 10

## Sum
vsum = v.sum()

assert vsum == (v[-1] * (v[-1] + 1)) / 2

# -----

A = np.array([
    [1, 2],
    [3, 4]
])

# Works because A shares same number of row-wise 
# elements as the new array 
A + np.array([10,20])

try:
    # Fails because different number of elements
    A + np.array([10, 20, 30])
    assert False
except ValueError:
    pass

# -----

B = np.array([
    [5, 6],
    [7, 8],
])

## Element wise *
A * B

## Matrix multiplication
A @ B

# -----

rv = np.random.rand(1000)

print(rv.mean())
print(rv.std())
print(rv.min())
print(rv.max())

# -----

X = np.array([
    900,
    1200,
    1500,
    1800,
    2200,
    2600
])

y = np.array([
    180000,
    230000,
    275000,
    330000,
    410000,
    495000
])

import matplotlib.pyplot as plt

plt.scatter(X, y)
plt.xlabel("Square Footage")
plt.ylabel("Price")
plt.title("House Price vs. Square Footage")
plt.show()