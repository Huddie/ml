# ML Engineering Apprenticeship

# Week 1 — Lesson 2
# Your First Machine Learning Model (Linear Regression)

**Goal:** Build your first machine learning model from scratch and understand what it means for a model to "learn."

**Estimated Time:** 2–3 hours

---

# Learning Objectives

By the end of this lesson you should be able to:

- Explain what a machine learning model is.
- Explain what "training" means.
- Understand the equation of a line in the context of ML.
- Generate predictions from a model.
- Measure prediction error.
- Compute Mean Squared Error (MSE).
- Visualize predictions against real data.
- Understand why optimization is the heart of machine learning.

---

# The Problem

Imagine you work for Zillow.

You have historical housing data.

| Square Feet | Price |
|-------------:|------:|
| 900 | 180000 |
| 1200 | 230000 |
| 1500 | 275000 |
| 1800 | 330000 |
| 2200 | 410000 |
| 2600 | 495000 |

A customer asks:

> How much is a **2000 sqft** house worth?

There isn't one in the dataset.

How can we estimate the price?

---

# A Traditional Programming Approach

You might write something like:

```python
if sqft == 900:
    return 180000

if sqft == 1200:
    return 230000
```

This clearly doesn't scale.

We need something better.

---

# A Machine Learning Approach

Suppose the relationship between square footage and price is approximately a straight line.

```
Price

500k |                        •
     |
400k |                  •
     |
300k |            •
     |
200k |      •
     |
100k |
     +------------------------------
        1000    1500    2000    2500
             Square Feet
```

Instead of memorizing every house, we'll learn the equation of the line.

---

# The Model

Our model is simply:

```
y = mx + b
```

Where:

- `x` = square footage
- `y` = predicted house price
- `m` = slope
- `b` = intercept

This equation is called our **model**.

---

# What Is Training?

Training means discovering the values of:

- `m`
- `b`

that best fit the data.

That's it.

Machine learning is not magic.

It is searching for the best parameters.

---

# Project Setup

Create:

```
week01/
    linear_regression.py
```

---

# Step 1 — Create the Dataset

```python
import numpy as np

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
```

Think of:

- `X` as the inputs
- `y` as the correct answers

---

# Step 2 — Guess a Model

Pretend we already know the line.

Choose:

```python
m = 200
b = 10000
```

These numbers are completely arbitrary.

Now generate predictions.

```python
predictions = m * X + b
```

Print:

```python
print(predictions)
```

---

# Observation

Notice there is **no loop**.

NumPy automatically computes every prediction.

This is vectorization.

---

# Step 3 — Compare Predictions to Reality

Print:

```python
print(predictions)

print(y)
```

They will not match.

That's expected.

---

# Step 4 — Compute the Error

For each prediction:

```
Error = Prediction - Actual
```

Implement:

```python
errors = predictions - y
```

Print:

```python
print(errors)
```

Interpretation:

- Positive → predicted too high
- Negative → predicted too low

---

# Step 5 — Why We Square Errors

Suppose the errors are:

```
100
-100
```

Adding them gives:

```
0
```

That incorrectly suggests the model is perfect.

Instead we square every error.

```python
errors ** 2
```

Now every error is positive.

Large mistakes are penalized more heavily.

---

# Step 6 — Mean Squared Error (MSE)

Compute:

```python
mse = np.mean(errors ** 2)
```

This is called **Mean Squared Error**.

It tells us how wrong our model is.

Smaller is better.

The goal of training is simply:

> Find values of `m` and `b` that minimize the MSE.

---

# Step 7 — Experiment

Change:

```python
m = 200
b = 10000
```

Try many combinations.

Suggested slopes:

```
100
150
175
200
225
250
300
```

Suggested intercepts:

```
0
10000
25000
50000
75000
```

Record:

- slope
- intercept
- resulting MSE

Notice which combinations improve the fit.

---

# Step 8 — Visualize the Model

Install matplotlib if needed.

```python
import matplotlib.pyplot as plt
```

Create a scatter plot of the real data.

```python
plt.scatter(X, y, label="Actual")
```

Plot your prediction line.

```python
plt.plot(X, predictions, color="red", label="Prediction")
```

Finish with:

```python
plt.xlabel("Square Feet")
plt.ylabel("House Price")
plt.title("Linear Regression")

plt.legend()

plt.show()
```

Observe:

- Is the line above the data?
- Below the data?
- Too steep?
- Too flat?

---

# Assignment

Complete:

```
week01/
    linear_regression.py
```

Your program should:

- Create the dataset.
- Define `m` and `b`.
- Compute predictions.
- Compute errors.
- Compute MSE.
- Plot the prediction line.
- Try at least **10** different combinations of `m` and `b`.
- Record which combination produces the lowest MSE.

---

# Questions to Answer

1. What is a model?
2. What do `m` and `b` represent?
3. Why do we compute prediction errors?
4. Why do we square the errors?
5. Why do we average them?
6. What does MSE measure?
7. What does training actually mean?

---

# Definition of Done

You should be able to explain, without looking anything up:

- What Linear Regression is.
- Why it works.
- How predictions are generated.
- How errors are computed.
- Why MSE exists.
- Why minimizing MSE improves the model.

You should also be able to implement the entire lesson from memory.

---

# Looking Ahead

Right now **you** are manually choosing:

- `m`
- `b`

That doesn't scale.

The obvious next question is:

> **How can a computer automatically change `m` and `b` to reduce the MSE?**

The answer is **Gradient Descent**, one of the most important algorithms in all of machine learning.

In the next lesson, we'll build Gradient Descent ourselves and watch the computer learn the correct line without us guessing the parameters.