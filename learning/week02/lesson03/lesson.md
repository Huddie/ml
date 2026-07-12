# ML Engineering Apprenticeship

# Week 2 — Lesson 3

# Hidden Layers: Learning Features Automatically

**Goal:** Build your first neural network and understand why hidden layers exist.

**Estimated Time:** 5–8 hours

**Nanograd++ Feature:** `Linear` layer abstraction

---

# Why This Lesson Exists

Last lesson you discovered something profound.

Your optimizer worked.

Your gradients worked.

Your implementation worked.

Yet the model failed.

The problem wasn't optimization.

The problem was the model itself.

Today we'll fix that.

---

# Learning Objectives

By the end of this lesson you should understand:

* What a hidden layer is
* Why hidden layers learn features
* Why ReLU is useful
* How layers compose
* Why neural networks are still "just functions"

---

# Part 1 — A Thought Experiment

Suppose someone gives you this feature:

```
x3 = x1 XOR x2
```

Now your model becomes

```
x1
x2
x3

↓

Linear

↓

Sigmoid
```

Suddenly XOR becomes trivial.

The only thing missing before was the right feature.

Question:

Where did that feature come from?

A human invented it.

---

# Part 2 — Replace Humans

Instead of writing

```
x3 = ...
```

yourself...

what if another model computed it?

```
x1
x2

↓

Linear

↓

ReLU

↓

Feature

↓

Linear

↓

Sigmoid
```

That middle value is no longer hand-written.

It is learned.

---

# Exercise 1

Draw this architecture.

Label every arrow with its shape.

For our XOR dataset:

```
Input: 2

↓

Hidden: 2

↓

Output: 1
```

Write down:

* weights
* biases
* activations

Don't write code yet.

Understand the flow.

---

# Part 3 — Forward Pass

Suppose

```
Hidden Layer

h = ReLU(XW₁ + b₁)

Output Layer

ŷ = sigmoid(hW₂ + b₂)
```

Notice something.

This is literally:

Linear

↓

ReLU

↓

Linear

↓

Sigmoid

Exactly the building blocks you already know.

Nothing magical happened.

---

# Exercise 2

Implement the forward pass in NumPy.

Do NOT use your training loop yet.

Hardcode some weights.

Print:

```
Hidden activations

Output logits

Output probabilities
```

Watch every intermediate value.

---

# Part 4 — Matrix Shapes

This is the first truly important matrix lesson.

Suppose

```
Batch size = 4

Features = 2

Hidden neurons = 3
```

Then

```
X

shape

(4,2)
```

Weights

```
W₁

shape

(2,3)
```

After multiplication

```
(4,2)

@

(2,3)

↓

(4,3)
```

Every row is one sample.

Every column is one learned feature.

Understand this deeply.

---

# Exercise 3

Print every shape.

```
X

W₁

Hidden

W₂

Output
```

Verify them.

Do not continue until every shape makes sense.

---

# Part 5 — What Is a Hidden Neuron?

Imagine one hidden neuron learns

```
Is x1 > x2 ?
```

Another learns

```
Are both inputs positive?
```

Another learns

```
Is x1 close to zero?
```

Nobody programmed these.

Gradient descent discovered them.

The hidden layer is literally inventing new features.

---

# Part 6 — Why ReLU?

Suppose we removed ReLU.

Then we'd have

```
Linear

↓

Linear
```

But

```
Linear(Linear(x))
```

is still just another linear function.

You haven't increased the model's power.

ReLU breaks that.

It introduces non-linearity.

Without it, deep learning wouldn't exist.

---

# Exercise 4

Prove to yourself:

```
(W₂(W₁x+b₁)+b₂)

=

W'x+b'
```

This explains why stacking linear layers without an activation accomplishes nothing.

---

# Nanograd++

Today we stop thinking in terms of operations.

Start thinking in terms of modules.

Create your first abstraction:

```
Linear
```

Conceptually:

```
class Linear {

forward(x)

parameters()

}
```

It owns:

* weights
* bias

Internally it performs

```
xW+b
```

This is the first reusable building block.

Don't implement training yet.

Only forward.

---

# Architecture Direction

Eventually your models should look like

```
Sequential(

Linear(...),

ReLU(),

Linear(...),

Sigmoid()

)
```

Notice how similar this already feels to PyTorch.

That's intentional.

---

# Enterprise Lens

This is where model architecture begins.

A production recommendation model might be

```
User Features

↓

Embedding

↓

MLP

↓

Probability
```

A fraud model

```
Transaction

↓

Feature Encoder

↓

MLP

↓

Fraud Score
```

An LLM

```
Tokens

↓

Embedding

↓

Transformer Blocks

↓

Vocabulary Logits
```

Different architectures.

Same idea.

Everything is layers.

---

# Definition of Done

You should have:

* Drawn a 2→2→1 network.
* Implemented a NumPy forward pass.
* Understood every matrix shape.
* Proven why Linear→Linear is still linear.
* Built the first `Linear` module in nanograd++.

If this lesson clicks, you'll realize something huge:

A neural network is not a fundamentally different kind of model.

It is simply a composition of the pieces you've already built.
