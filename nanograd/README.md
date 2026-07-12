# nanograd

A small C++26 autograd engine. `core` provides `nanograd::core::Scalar`, a
scalar value that builds a computation graph as you use it and can run
reverse-mode autodiff via `backward()`. `programs/` holds small executables
for playing around with the types in `core`.

## Requirements

- CMake 3.25+
- A C++26 compiler (tested with Apple Clang 21)
- [Eigen3](https://eigen.tuxfamily.org) (`brew install eigen`)
- Optional: [Ninja](https://ninja-build.org) (`brew install ninja`)

## Build

Out-of-source builds are required (the root `CMakeLists.txt` will refuse to
configure otherwise).

Makefiles (default generator):

```sh
cmake -S . -B build
cmake --build build
```

Ninja:

```sh
cmake -S . -B build -G Ninja
cmake --build build
```

## Run

```sh
./build/bin/scalar_playground
```

## Layout

- `cmake/` — shared build functions (`nanograd_add_library`,
  `nanograd_add_executable`, etc.), included via `find_package(NanogradBase)`.
- `core/` — the `core` library (`Scalar`, `Tape`, the `DifferentiableValue`
  concept).
- `programs/` — standalone executables that link against `core`.
