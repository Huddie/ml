# ML Engineering Apprenticeship

# Week 2 — Lesson 1
# Logistic Regression: Your First Classifier

**Goal:** Learn how machines make decisions instead of predictions.

**Estimated Time:** 4-6 hours

**Nanograd Feature:** `sigmoid()`

---

# Why This Lesson Exists

So far we've solved one kind of problem:

> "Given a house, predict its price."

That's called **regression**.

But most machine learning isn't trying to predict a number.

It's trying to make a decision.

Examples:

- Spam or Not Spam
- Fraud or Legitimate
- Dog or Cat
- Customer Will Churn?
- Cancer or Healthy
- User Will Click?

These are **classification** problems.

Today you'll build your first classifier.

---

# Learning Objectives

By the end of this lesson you should understand:

- Regression vs Classification
- Why a straight line isn't enough
- Probability
- The Sigmoid function
- Logistic Regression
- Binary Cross Entropy (high level)
- Decision boundaries

---

# Part 1 — A New Dataset

Instead of house prices, imagine a hiring problem.

```
Years of Experience    Hire?
-------------------------------
0                      No
1                      No
2                      No
3                      No
4                      Yes
5                      Yes
6                      Yes
7                      Yes
8                      Yes
```

Represent it as NumPy arrays.

```python
X = np.array([...])
Y = np.array([...])
```

Notice something.

The labels aren't prices.

They're:

```
0

or

1
```

---

# Part 2 — Why Linear Regression Fails

Suppose we fit a line.

```
Experience

↓

Prediction

↓

4.73
```

What does:

```
4.73
```

mean?

Nothing.

We wanted:

```
Yes

or

No
```

Linear regression predicts unbounded numbers.

Classification needs probabilities.

---

# Part 3 — Thinking in Probabilities

Instead of predicting:

```
Salary = $120,000
```

Predict:

```
Probability(Hire) = 0.91
```

Now the output has meaning.

```
0.00 = definitely no

0.50 = uncertain

1.00 = definitely yes
```

---

# Part 4 — The Sigmoid Function

The sigmoid converts any real number into a probability.

```
           1
σ(x) = -----------
        1 + e^-x
```

Properties:

```
Input      Output

-100       ~0

0          0.5

100        ~1
```

Plot it.

Use matplotlib.

Study the shape.

Ask yourself:

> Why is this better than a straight line?

---

# Exercise 1

Implement:

```python
def sigmoid(x):
    ...
```

Verify:

```
sigmoid(-100)

≈ 0
```

```
sigmoid(0)

== 0.5
```

```
sigmoid(100)

≈ 1
```

---

# Part 5 — Logistic Regression

Our model becomes:

```
z = m*x + b

↓

σ(z)

↓

Probability
```

Notice something.

Linear regression hasn't disappeared.

We've simply wrapped it.

---

# Exercise 2

Implement:

```python
predict_probability(...)
```

which returns values between

```
0

and

1
```

---

# Part 6 — Making Decisions

Eventually we need an answer.

```
Probability

↓

Threshold

↓

Decision
```

Convention:

```
p >= 0.5

↓

Positive
```

Otherwise:

```
Negative
```

---

# Exercise 3

Implement:

```python
predict(...)
```

returning

```
0

or

1
```

---

# Part 7 — Loss

For today...

Continue using MSE.

Yes.

That's wrong.

We're intentionally doing something imperfect.

Next lesson we'll learn why.

---

# Exercise 4

Train your logistic regression using the same training loop from Week 1.

Only the model changes.

Everything else should remain identical.

---

# What You Need to Record

Every iteration, save:

```
loss
m
b
```

Right now `TrainingLoop.run` only hands back the final iteration.

Modify it to return every iteration instead:

```python
history = tl.run(...)

losses = [s["loss"] for s in history]
```

Then plot:

```python
plt.plot(losses)
```

---

## A Good Run

```
Loss

8 ┐
  │\
6 │ \
  │  \
4 │   \
  │    \
2 │      \____
  └──────────────
      Iteration
```

Nice and smooth.

---

## Learning Rate Too Small

```
Loss

8 ┐
  │\
  │ \
  │  \
  │   \
  │    \
7 │     \
  └──────────────
```

It's learning...

...but painfully slowly.

---

## Learning Rate Too Large

```
Loss

8 ┐
  │\      /\
6 │ \    /  \
  │  \  /    \
4 │   \/      \
  │
2 │
  └──────────────
```

Notice it bounces.

It overshoots the minimum.

---

## Really Too Large

```
Loss

8 ┐
  │
20│
  │
40│
  │
80│
  │
  └──────────────
```

It explodes.

---

## Even Better: Plot the Parameters

Imagine plotting `m` over time.

Good:

```
0
|
|
|
|
\
 \
  \
   \
    \
     1.22
```

Bad:

```
0

|

|\
| \
|  \
|   /
|  /
| /
|/

1.2
```

It's bouncing around.

---

# Experiment — Break Gradient Descent

Don't change your model.

Only change:

```python
GradientDecent(lr=?)
```

Run:

```
0.0001
0.001
0.01
0.1
0.5
1
5
10
```

For each run, print the final loss and plot loss vs iteration.

You'll immediately start seeing why gradient descent is called "finicky."

---

# Why Your Run Might Still Look Stable

Your dataset is incredibly nice:

```
0 0 0 0 1 1 1 1 1
```

It's:

- tiny
- perfectly separable
- one-dimensional
- no noise

Gradient descent loves datasets like this.

The "finicky" behavior becomes much more obvious with:

- more dimensions
- noisy labels
- overlapping classes
- larger datasets

---

# One Last Observation

Look at your learned probabilities:

```
0.016
0.053
0.160
0.393
0.688
0.883
0.963
0.989
0.997
```

Those are actually beautiful.

Notice where the decision boundary is:

```
x = 3 → 39%
x = 4 → 69%
```

So the model has learned:

> "Somewhere between 3 and 4 years of experience, I'm about 50% confident you'd hire the candidate."

---

# Questions

1. Why can't linear regression solve classification?

2. Why does sigmoid always return values between 0 and 1?

3. Why is 0.5 a reasonable default threshold?

4. What would happen if we changed the threshold to 0.9?

---

# Nanograd++

Today's model requires one new primitive.

Implement:

```cpp
Scalar sigmoid() const;
```

or

```cpp
sigmoid(const Scalar&)
```

Your implementation should:

- Compute the forward value.
- Record the operation on the tape.
- Implement the local derivative for the backward pass.

Do **not** implement tensors.

Do **not** implement vectors.

Do **not** implement matrices.

One scalar operation.

That's it.

---

# Enterprise Lens

Classification is one of the most common ML tasks in industry.

Examples:

| Company | Classification Task |
|----------|---------------------|
| Email providers | Spam detection |
| Banks | Fraud detection |
| Netflix | Will this user click? |
| LinkedIn | Will this candidate respond? |
| Uber | Will this ride be canceled? |
| Healthcare | Disease prediction |

Although today's dataset is tiny, the exact same mathematical model was historically used in many production systems before deep learning became dominant.

Even today, logistic regression remains a strong baseline because it is fast, interpretable, and easy to deploy.

---

# Definition of Done

You should have:

- A working sigmoid implementation.
- A logistic regression model.
- A classifier returning 0 or 1.
- A training loop reusing your Week 1 architecture.
- A sigmoid operation added to nanograd.
- A plot showing the sigmoid curve.

Most importantly, you should understand the conceptual shift:

Regression answers:

> "How much?"

Classification answers:

> "How likely?"

That change—from predicting values to predicting probabilities—is one of the biggest transitions in machine learning.