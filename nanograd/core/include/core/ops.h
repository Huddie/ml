// Nanograd
// ops.h

#pragma once

#include "core/arithmetic.h"

#include <tuple>

namespace nanograd::core {

// Satisfied by any value-handle type V (e.g. Value<T>) that exposes
// v.compute<Op>(rest...) for the given operand types, without Op needing to
// know anything about V's definition.
template <typename Op, typename V, typename... Rest>
concept ComputableWith = requires(const V& v, const Rest&... rest) {
    v.template compute<Op>(rest...);
};

// Usage: x.compute<Add>(y) or Add::apply(x, y)
//
// operator+ is elementwise, and d(a+b)/da = d(a+b)/db = 1, so the upstream
// gradient passes through unchanged to both inputs.
struct Add {
    template <Arithmetic T>
    static T forward(T a, T b) {
        return a + b;
    }

    template <Arithmetic T>
    static std::tuple<T, T> backward(T /*a*/, T /*b*/, T /*out*/, T dOut) {
        return {dOut, dOut};
    }

    template <typename V>
        requires ComputableWith<Add, V, V>
    static V apply(const V& a, const V& b) {
        return a.template compute<Add>(b);
    }
};

// Usage: x.compute<Mul>(y) or Mul::apply(x, y)
//
// Mul is elementwise (Hadamard) multiply, not linear-algebra matrix
// multiplication (see MatMul for that - T's `*` is a real matrix product).
// backward's local factors ({b, a}) are elementwise, combined with dOut via
// chain_mul.
struct Mul {
    template <Arithmetic T>
    static T forward(T a, T b) {
        return a.cwiseProduct(b);
    }

    template <Arithmetic T>
    static std::tuple<T, T> backward(T a, T b, T /*out*/, T dOut) {
        return {chain_mul(b, dOut), chain_mul(a, dOut)};
    }

    template <typename V>
        requires ComputableWith<Mul, V, V>
    static V apply(const V& a, const V& b) {
        return a.template compute<Mul>(b);
    }
};

// Usage: a.compute<MatMul>(b) or MatMul::apply(a, b)
//
// Real linear-algebra matrix product (contracts over the shared dimension),
// unlike Mul's elementwise product. Its Jacobian isn't diagonal, so the
// upstream gradient can't be combined via a per-element "local factor" the
// way the elementwise ops above do: dA is the full contraction dOut * B^T,
// and dB is A^T * dOut.
struct MatMul {
    template <Arithmetic T>
    static T forward(T a, T b) {
        return a * b;
    }

    template <Arithmetic T>
    static std::tuple<T, T> backward(T a, T b, T /*out*/, T dOut) {
        return {dOut * b.transpose(), a.transpose() * dOut};
    }

    template <typename V>
        requires ComputableWith<MatMul, V, V>
    static V apply(const V& a, const V& b) {
        return a.template compute<MatMul>(b);
    }
};

// Usage: x.compute<Negate>() or Negate::apply(x)
//
// unary operator- is elementwise, and d(-x)/dx = -1, so the upstream
// gradient just flips sign.
struct Negate {
    template <Arithmetic T>
    static T forward(T x) {
        return -x;
    }

    template <Arithmetic T>
    static std::tuple<T> backward(T /*x*/, T /*out*/, T dOut) {
        return {-dOut};
    }

    template <typename V>
        requires ComputableWith<Negate, V>
    static V apply(const V& x) {
        return x.template compute<Negate>();
    }
};

// Usage: x.compute<Sigmoid>() or Sigmoid::apply(x)
struct Sigmoid {
    template <Arithmetic T>
    static T forward(T x) {
        T neg_x = -x;
        T denom = ones_like(x) + exp_of(neg_x);
        return denom.cwiseInverse();
    }

    // Local derivative expressed in terms of the forward output, not x:
    // d(sigmoid)/dx = sigmoid(x) * (1 - sigmoid(x)), elementwise, combined
    // with dOut via chain_mul.
    template <Arithmetic T>
    static std::tuple<T> backward(T /*x*/, T out, T dOut) {
        T one_minus_out = ones_like(out) - out;
        T local = chain_mul(out, one_minus_out);
        return {chain_mul(local, dOut)};
    }

    template <typename V>
        requires ComputableWith<Sigmoid, V>
    static V apply(const V& x) {
        return x.template compute<Sigmoid>();
    }
};

// Usage: x.compute<ReLU>() or ReLU::apply(x)
struct ReLU {
    template <Arithmetic T>
    static T forward(T x) {
        return max_with_zero(x);
    }

    // Local derivative expressed in terms of the forward output, not x:
    // d(relu)/dx = 1 if x > 0 (equivalently out > 0), else 0, elementwise,
    // combined with dOut via chain_mul.
    template <Arithmetic T>
    static std::tuple<T> backward(T /*x*/, T out, T dOut) {
        return {chain_mul(positive_mask(out), dOut)};
    }

    template <typename V>
        requires ComputableWith<ReLU, V>
    static V apply(const V& x) {
        return x.template compute<ReLU>();
    }
};


}  // namespace nanograd::core
