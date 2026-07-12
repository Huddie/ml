# ml

Personal machine learning learning journey — built from first principles.

- **[`learning/`](learning)** — a self-paced Python curriculum (NumPy → linear
  regression → logistic regression → neural networks), organized by week and
  lesson. Each lesson folder has a `lesson.md` and a runnable script. Shared
  helpers live in `learning/lib/` (`funcs.py`, `grad.py`, `plotting.py`).
- **[`nanograd/`](nanograd/README.md)** — a small C++26 autograd engine built
  alongside the Python lessons, implementing the same ideas (`Scalar`,
  reverse-mode autodiff) in C++.

## Setup

```sh
uv sync
```

## Running a lesson

```sh
make <week>.<lesson>   # e.g. make 1.2 -> learning/week01/lesson02
```

See [`nanograd/README.md`](nanograd/README.md) for building the C++ engine.
