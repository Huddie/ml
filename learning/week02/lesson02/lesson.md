# ML Engineering Apprenticeship

# Week 2 — Lesson 2
# The Limits of Linear Models

**Goal:** Discover why we need neural networks.

**Estimated Time:** 4-6 hours

**Nanograd++ Feature:** ReLU

---

# Why This Lesson Exists

You've built:

- Linear Regression
- Logistic Regression
- Gradient Descent
- Automatic Differentiation

At this point, you might reasonably think:

> "If linear regression works so well, why did anyone invent neural networks?"

Today you'll discover the answer experimentally.

---

# Learning Objectives

By the end of this lesson you should understand:

- Linear decision boundaries
- Why some datasets are impossible for logistic regression
- Model capacity
- Feature engineering
- Why hidden layers exist
- ReLU (intuitively)

---

# Part 1 — A Dataset That Breaks Logistic Regression

Consider this dataset.

```
x1   x2   y

0    0    0
0    1    1
1    0    1
1    1    0
```

This is called XOR.

Plot it.

Use different colors for the two classes.

Spend a few minutes looking at it before writing any code.

Question:

Can you draw one straight line separating the classes?

---

# Exercise 1

Create the dataset.

Plot it.

Don't train anything yet.

Just convince yourself visually.

---

# Part 2 — Try Anyway

Train logistic regression.

Exactly the same training loop.

Exactly the same optimizer.

Exactly the same loss.

Only change the dataset.

Observe:

- Loss
- Predictions
- Decision boundary

---

# Exercise 2

Try many learning rates.

Try many random initializations.

Try many iterations.

Can you ever reach perfect accuracy?

---

# Part 3 — Why?

The optimizer isn't failing.

Gradient descent isn't failing.

Autograd isn't failing.

The model simply cannot represent the function.

This is called **underfitting**.

The model is too simple.

---

# Part 4 — Feature Engineering

Suppose I give the model a new feature.

Instead of only:

```
x1
x2
```

I also provide:

```
x3 = x1 * x2
```

Now train again.

Did performance improve?

What if you invent other features?

```
x1 + x2

x1*x2

x1²

x2²
```

---

# Exercise 3

Engineer at least three new features.

Retrain.

Did anything improve?

---

# Part 5 — The Big Idea

Historically, people spent enormous effort manually inventing features.

Examples:

Image recognition:

```
Edge detector

↓

Corner detector

↓

Texture detector
```

Speech recognition:

```
MFCC

↓

Energy

↓

Pitch
```

Fraud detection:

```
Transactions today

Average purchase

Distance from home
```

Humans designed these features by hand.

---

# Part 6 — Neural Networks

A neural network does something remarkable.

Instead of us inventing features...

it learns them.

Conceptually:

```
Raw Inputs

↓

Linear

↓

ReLU

↓

Linear

↓

Sigmoid
```

That middle representation is a learned feature space.

You don't tell the network what features to compute.

Gradient descent discovers useful ones.

This is one of the biggest ideas in modern machine learning.

---

# Part 7 — Meet ReLU

The next activation we'll learn is:

```
ReLU(x) = max(0, x)
```

Plot it.

Notice:

Negative values become zero.

Positive values stay unchanged.

Question:

Why might this be easier to optimize than sigmoid?

Don't worry if you don't know yet.

We'll answer that soon.

---

# Exercise 4

Implement:

```python
def relu(x):
    ...
```

Verify:

```
relu(-5) == 0

relu(3) == 3
```

Plot it.

---

# Nanograd++

Implement one new operation.

```
ReLU
```

Forward:

```
max(0, x)
```

Backward:

```
1 if x > 0

0 otherwise
```

Nothing else.

No layers.

No tensors.

One scalar operation.

---

# Questions

1. Why can't logistic regression solve XOR?

2. Why doesn't increasing training iterations help?

3. Why doesn't a better optimizer help?

4. What problem is feature engineering trying to solve?

5. How might hidden layers replace manual feature engineering?

---

# Enterprise Lens

Many production ML failures are **not optimization problems**.

They're **representation problems**.

Teams often spend days tuning:

- learning rate
- optimizer
- epochs

when the real issue is that the model simply cannot express the relationship in the data.

One of the most valuable instincts an ML engineer develops is recognizing the difference between:

> "The model isn't trained well."

and

> "The model cannot represent the solution."

Those require completely different fixes.

---

# Definition of Done

You should have:

- Plotted the XOR dataset.
- Trained logistic regression and observed it fail.
- Tried feature engineering.
- Implemented ReLU in Python.
- Implemented ReLU in nanograd++.
- Understood why neural networks were invented.

Most importantly, you should leave this lesson with a question:

> "If adding manually engineered features helps...

> ...could a model learn those features automatically?"

That question leads directly to neural networks.