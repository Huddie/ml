# ML Engineering Apprenticeship

# Week 1 — NumPy Fundamentals & Your First Machine Learning Model

**Goal:** Learn the essential NumPy concepts used in Machine Learning and prepare to build your first learning algorithm from scratch.

**Estimated Time:** 8–10 hours

---

# Learning Objectives

By the end of Week 1 you should be able to:

- Explain what Machine Learning actually is.
- Understand why nearly every ML model operates on vectors and matrices.
- Use NumPy comfortably for common operations.
- Explain broadcasting.
- Explain the difference between element-wise multiplication and matrix multiplication.
- Manipulate datasets using NumPy.
- Visualize simple datasets.
- Be ready to implement Linear Regression from scratch in Week 2.

---

# Part 1 — What is Machine Learning?

Traditional programming looks like this:

```
Rules + Data
        ↓
    Program
        ↓
     Answers
```

Machine Learning reverses the process.

```
Data + Answers
        ↓
 Learning Algorithm
        ↓
     Model (Rules)
```

Instead of writing the rules yourself, the algorithm discovers them from data.

Almost every machine learning algorithm can be thought of as:

```
Data
    ↓
Numbers
    ↓
Vectors
    ↓
Matrices
    ↓
Math
    ↓
Predictions
```

This is why NumPy and Linear Algebra are everywhere.

---

# Part 2 — NumPy Essentials

Import NumPy:

```python
import numpy as np
```

---

## Arrays

Create a vector:

```python
x = np.array([1, 2, 3])
```

or

```python
x = np.arange(1, 4)
```

A NumPy array is called an **ndarray**.

It is the fundamental data structure used throughout machine learning.

---

## Shape

Always know the shape of your data.

```python
x.shape
```

Output:

```python
(3,)
```

Meaning:

- 1 dimension
- 3 elements

Now create a matrix:

```python
A = np.array([
    [1,2,3],
    [4,5,6]
])
```

Visualized:

```
1 2 3
4 5 6
```

Shape:

```python
A.shape
```

Output:

```python
(2,3)
```

Meaning:

- 2 rows
- 3 columns

---

## Element-wise Operations

Given

```python
x = np.array([1,2,3])
```

Addition:

```python
x + 5
```

Output:

```
[6 7 8]
```

Multiplication:

```python
x * 10
```

Output:

```
[10 20 30]
```

Square:

```python
x ** 2
```

Output:

```
[1 4 9]
```

Notice there are no loops.

NumPy performs the operation on every element automatically.

---

## Statistics

Useful methods:

```python
x.mean()

x.std()

x.min()

x.max()

x.sum()
```

These are used constantly in ML.

---

## Random Numbers

Generate random values:

```python
np.random.rand(5)
```

Generate samples from a normal distribution:

```python
np.random.randn(5)
```

Random initialization is a fundamental concept in machine learning.

---

# Part 3 — Broadcasting

Consider:

```python
A = np.array([
    [1,2,3],
    [4,5,6]
])
```

Shape:

```
(2,3)
```

Now:

```python
A + 10
```

NumPy behaves as though the scalar became

```
10 10 10
10 10 10
```

Result:

```
11 12 13
14 15 16
```

---

Now try:

```python
A + np.array([10,20,30])
```

NumPy broadcasts the row vector to every row.

Conceptually:

```
A

1 2 3
4 5 6

+

10 20 30
10 20 30
```

Result:

```
11 22 33
14 25 36
```

---

Now try:

```python
A + np.array([10,20])
```

This fails because the vector has only 2 values while the matrix has 3 columns.

NumPy cannot determine how to align the values.

For now, remember:

- Scalars broadcast everywhere.
- Matching row vectors broadcast across rows.
- Mismatched dimensions raise an error.

---

# Part 4 — Matrix Multiplication

This distinction is extremely important.

Element-wise multiplication:

```python
A * B
```

Each element is multiplied independently.

Example:

```
1 2      10 20
3 4   *  30 40
```

Result:

```
10 40
90 160
```

---

Matrix multiplication:

```python
A @ B
```

Uses Linear Algebra.

Rows of the first matrix are multiplied by columns of the second matrix.

Nearly every neural network is built from repeated matrix multiplication.

Never confuse:

```
*
```

with

```
@
```

---

# Part 5 — Assignment

Create:

```
week01/
    numpy_basics.py
```

Complete the following.

---

## Exercise 1 — Arrays

Create:

- Vector containing 1–10
- 3×3 matrix

Print:

```python
.shape
```

for each.

---

## Exercise 2 — Element-wise Operations

Using your vector:

Compute:

- +5
- *10
- squared values

Print every result.

---

## Exercise 3 — Statistics

Using the vector:

Print:

- Mean
- Standard Deviation
- Minimum
- Maximum
- Sum

---

## Exercise 4 — Broadcasting

Create

```python
A = np.array([
    [1,2,3],
    [4,5,6]
])
```

Compute:

```python
A + np.array([10,20,30])
```

In a comment explain why it works.

Then try

```python
A + np.array([10,20])
```

Observe the error.

Explain why NumPy cannot perform the operation.

---

## Exercise 5 — Matrix Multiplication

Create two compatible matrices.

Show both

```python
A * B
```

and

```python
A @ B
```

Print both results.

Explain the difference in comments.

---

## Exercise 6 — Random Data

Create:

```python
np.random.rand(1000)
```

Print:

- Mean
- Standard Deviation
- Minimum
- Maximum

---

# Mini Project — Housing Dataset

Create two arrays.

House size (square feet):

```python
X = np.array([
    900,
    1200,
    1500,
    1800,
    2200,
    2600
])
```

House prices:

```python
y = np.array([
    180000,
    230000,
    275000,
    330000,
    410000,
    495000
])
```

Using matplotlib:

- Create a scatter plot.
- Label both axes.
- Give the chart a title.

Do **not** fit a line yet.

Simply visualize the data.

---

# Reading

Read enough documentation to answer the following questions in your own words.

1. What is an ndarray?
2. Why is NumPy faster than Python lists?
3. What is vectorization?
4. What is broadcasting?

Do not memorize.

Aim to understand.

---

# Definition of Done

You should be able to answer these without looking anything up.

1. What is an ndarray?
2. What is the difference between a vector and a matrix?
3. What does `.shape` return?
4. Why is NumPy used instead of Python lists?
5. What is vectorization?
6. Explain broadcasting in your own words.
7. What is the difference between `*` and `@`?
8. Why is matrix multiplication so important in machine learning?

---

# Stretch Goals

1. Create a function that accepts any 2D NumPy array and returns:

- Number of rows
- Number of columns
- Row sums
- Column sums
- Mean
- Standard deviation

2. Explore:

```python
np.zeros()

np.ones()

np.eye()

np.linspace()
```

Learn what each one creates.

---

# Looking Ahead (Week 2)

Next week you will build your first Machine Learning algorithm completely from scratch.

Topics include:

- Linear Regression
- Cost Functions
- Mean Squared Error
- Gradient Descent
- Model Training
- Visualization of Learning

By the end of Week 2, you will have written your own learning algorithm without using scikit-learn.