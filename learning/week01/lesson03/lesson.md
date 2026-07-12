# ML Engineering Apprenticeship

# Week 1 — Lesson 3
# Inventing Gradient Descent

**Goal:** Discover why brute force doesn't scale and invent Gradient Descent yourself before learning the calculus behind it.

**Also (Enterprise Lens):** Understand why feature storage and data consistency become critical as models move into production systems.

**Estimated Time:** 2–3 hours

---

# Learning Objectives

By the end of this lesson you should be able to:

- Explain why Grid Search is inefficient.
- View ML training as optimization over parameters.
- Understand the idea of a loss landscape.
- Implement a hill-climbing optimization algorithm.
- Understand why step size matters.
- Build intuition for Gradient Descent.
- Understand where “features” live in real ML systems (intro to feature stores).

---

# Recap

Last lesson you built:

```
y = mx + b
```

and learned to measure error using:

```
Mean Squared Error (MSE)
```

Then you manually tried many combinations of:

- slope (`m`)
- intercept (`b`)

and selected the best one.

This is called:

> Grid Search (brute force optimization)

It works—but does not scale.

---

# The Problem With Grid Search

Suppose:

```
7 slopes × 5 intercepts = 35 models
```

Now increase resolution:

```
10,000 × 10,000 = 100,000,000 models
```

Now imagine modern ML models:

- Millions to billions of parameters

Grid search becomes impossible.

We need a smarter approach.

---

# The Key Idea: Optimization Landscape

Every model has a function:

```
(m, b) → MSE
```

You can think of it as a surface:

```
           ^
   MSE     |
           |      /\ 
           |     /  \
           |    /    \
           |___/______\____> (m, b)
```

Your goal:

> Find the lowest point on this surface.

---

# First Intuition: Local Search

Instead of trying everything:

You only check nearby values.

Start at:

```
m = 200
```

Try:

```
199
200
201
```

Suppose results are:

| m | MSE |
|--:|----:|
|199|5200|
|200|4800|
|201|4500|

What do you do?

👉 Move to 201

---

# Continue the Process

Now repeat:

| m | MSE |
|--:|----:|
|201|4500|
|202|4300|
|203|4100|

Keep moving downhill.

Eventually:

| m | MSE |
|--:|----:|
|248|105|
|249|107|

Now increasing `m` makes things worse.

Stop.

You reached a local minimum.

---

# This Algorithm: Hill Climbing

You just built a working optimization algorithm.

Process:

```
1. Start somewhere
2. Check neighbors
3. Move to better neighbor
4. Repeat
```

---

# Programming Exercise — Hill Climbing

Create:

```
week01/hill_climbing.py
```

Start with:

```python
m = 200
b = 10000
```

Only optimize `m` first.

---

## Step 1 — Evaluate Current Model

Compute:

```python
mse_current
```

---

## Step 2 — Try Nearby Values

Compute:

```python
m + 1
m - 1
```

Compare:

- MSE(m - 1)
- MSE(m)
- MSE(m + 1)

---

## Step 3 — Move Directionally

If one neighbor is better:

- update `m`

---

## Step 4 — Repeat

Loop until no improvement.

Print:

```text
Iteration: 5
m: 217
MSE: 15322
```

---

# Step Size Experiment

Try different step sizes:

- 1 (slow but stable)
- 10 (faster but noisy)
- 0.1 (fine-grained but slower convergence)

Observe tradeoffs.

---

# Important Insight

You never told the computer:

> “The correct value of m is …”

You only provided:

- a model
- a loss function

The algorithm discovered improvement directions on its own.

This is **learning**.

---

# Enterprise Lens: Where Features Fit

So far, we assumed:

```python
X = square footage
```

But in real ML systems:

```
Raw Data → Feature Engineering → Model Input
```

This introduces a critical system:

## Feature Store (conceptual introduction)

A feature store is a system that ensures:

> The same features are used consistently in training and production.

---

## Why this matters

Imagine:

Training:

```text
sqft = 1200 (computed in batch pipeline)
```

Production:

```text
sqft = 1195 (computed in API layer)
```

Even small differences cause:

- model drift
- incorrect predictions
- production bugs that are hard to debug

---

## Minimal Feature Store (conceptual model)

We define:

```python
FEATURE_STORE = {
    "house_1": {"sqft": 900},
    "house_2": {"sqft": 1200}
}
```

Feature access becomes:

```
Raw ID → Feature Store → Model Input
```

---

## Why we mention this now

Because hill climbing is already operating on:

```
parameters (m, b)
```

But in real systems, you are also optimizing:

```
features + parameters
```

Later this becomes:

- feature pipelines
- Redis-based feature stores
- offline/online consistency systems

---

# Mental Model Upgrade

You should now see ML as:

```
Data Infrastructure
        +
Feature Engineering
        +
Optimization Algorithm
        +
Model
```

Not just "fitting a line."

---

# Questions

1. Why is Grid Search inefficient?
2. Why does Hill Climbing work?
3. What is a local minimum?
4. Why does step size matter?
5. What breaks if feature values differ between training and production?
6. What is the role of a feature store (conceptually)?

---

# Definition of Done

You should be able to:

- Explain why brute force search doesn't scale.
- Implement hill climbing for `m`.
- Describe what a loss landscape is.
- Explain why step size matters.
- Explain what a feature store is solving at a high level.
- Connect ML training to optimization over parameters.

---

# Looking Ahead

Next lesson we remove guesswork entirely.

Instead of checking:

```
m - 1
m + 1
```

We will compute the *direction of improvement mathematically*.

That leads to:

> Gradient Descent

The core algorithm behind nearly all modern machine learning systems, from linear regression to large language models.