# ML Engineering Apprenticeship

# Week 1 — Lesson 4
# Building a Trainable Model

**Goal:** Transform your linear regression code into a model that trains itself.

**Estimated Time:** 3–4 hours

---

# Why This Lesson Exists

So far you've written:

```
Prediction
↓

Loss
↓

Optimizer (Hill Climbing)
```

These are not separate ideas.

Together they form a **training loop**.

Every machine learning framework—from scikit-learn to PyTorch—does exactly this.

Today we're going to build one.

---

# Learning Objectives

By the end of this lesson you should be able to:

- Explain what "training" means.
- Build a reusable training loop.
- Understand what model parameters are.
- Understand what an optimizer does.
- Separate a model from its optimizer.
- Prepare for Gradient Descent without learning calculus yet.

---

# Step 1 — Think Like an ML Framework

Right now your code probably looks something like:

```python
prediction = linear_regression(m, X, b)

loss = mse(prediction, Y)

# manually improve m
```

Instead, think in terms of four independent pieces.

```
Model

↓

Loss Function

↓

Optimizer

↓

Training Loop
```

Every ML library is built around these four ideas.

---

# Step 2 — Define Responsibilities

## The Model

The model knows how to make predictions.

```python
prediction = model(X)
```

It knows nothing about:

- MSE
- optimization
- training

---

## The Loss Function

The loss answers one question.

```
How wrong was the prediction?
```

Nothing more.

---

## The Optimizer

The optimizer knows how to improve parameters.

It doesn't know anything about:

- houses
- prices
- datasets

It only knows:

```
Current parameters

↓

Current loss

↓

Choose better parameters
```

---

## The Training Loop

The training loop coordinates everything.

```
Predict

↓

Measure Error

↓

Improve Parameters

↓

Repeat
```

That is training.

---

# Step 3 — Refactor Your Code

Your code should naturally separate into functions.

Something like:

```python
predict(...)
```

```python
loss(...)
```

```python
optimize(...)
```

```python
train(...)
```

Don't worry about classes yet.

Good functions are enough.

---

# Step 4 — Build train()

Your training loop should look conceptually like:

```text
repeat

    prediction

    loss

    optimize

until finished
```

Notice something.

The training loop doesn't care HOW optimization works.

Today it's hill climbing.

Tomorrow it'll be Gradient Descent.

Later it'll be Adam.

The loop doesn't change.

---

# Step 5 — Write Your First Optimizer

For now, your optimizer can still use hill climbing.

Pseudo-code:

```
Given m

Check nearby values

Choose the better one

Return new m
```

That's enough.

Don't optimize b yet.

---

# Step 6 — Logging

Every iteration print something like:

```
Iteration: 12

m = 181

Loss = 15322
```

Watch the loss decrease.

This is one of the most important debugging tools in ML.

---

# Step 7 — Visualize Learning

Don't only plot the final line.

Every few iterations plot:

```
Current Prediction
```

You'll literally watch the model improve.

This builds intuition you'll use later with neural networks.

---

# Mini Refactor

By the end of this lesson, your code should feel organized.

Not because organization is the goal.

Because you'll soon swap one optimizer for another.

Good structure makes that easy.

---

# Assignment

Refactor your existing project into four conceptual pieces:

```
Model

Loss

Optimizer

Training Loop
```

Requirements:

- Keep your existing linear regression model.
- Keep MSE.
- Keep hill climbing.
- Build a reusable `train()` function.
- Plot the final model.
- Print the loss every iteration.

---

# Stretch Goal

Can your training loop accept **any optimizer**?

For example:

```python
train(
    model=model,
    optimizer=hill_climbing
)
```

Don't over-engineer it.

Just think about how you would separate responsibilities.

---

# Reflection

Today you didn't learn a new algorithm.

You learned something more important.

You learned the architecture shared by almost every machine learning framework.

The optimization algorithm is just one interchangeable component.

---

# Why Companies Care

Imagine PyTorch.

It doesn't know whether you're training:

- a house price predictor
- a recommendation model
- ChatGPT

The training loop is almost identical.

Only the model and optimizer change.

That's why ML frameworks are so flexible.

Today you've started building that same mental model.

---

# Definition of Done

You should finish this lesson with code that naturally separates:

- prediction
- loss
- optimization
- training

You should also be able to explain:

> "Training is simply repeatedly improving model parameters to reduce loss."

If you understand that sentence deeply, you've crossed one of the biggest conceptual milestones in machine learning.

---

# Looking Ahead

Our hill climbing optimizer works.

But it's inefficient.

In the next lesson we'll replace only **one function**:

```
optimize()
```

Everything else stays exactly the same.

That's the beauty of good software design—and one reason modern ML frameworks can support many different optimization algorithms without changing the rest of the training pipeline.