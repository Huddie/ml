// Nanograd
// arithmetic.h

#pragma once

#include <Eigen/Core>

#include <concepts>

namespace nanograd::core {

// Constrains the payload type a Tape can be instantiated with to a dense
// Eigen matrix expression - the only representation nanograd's ops support.
// A "scalar" is just a 1x1 matrix (see core/scalar.h); there is no separate
// scalar code path anywhere in core.
template <typename T>
concept Arithmetic = requires(T a, T b) {
    typename T::Scalar;
    { a.rows() } -> std::convertible_to<Eigen::Index>;
    { a.cols() } -> std::convertible_to<Eigen::Index>;
    { a + b } -> std::convertible_to<T>;
    { a - b } -> std::convertible_to<T>;
    { -a } -> std::convertible_to<T>;
    { a * b } -> std::convertible_to<T>;
    { a += b } -> std::same_as<T&>;
};

// Additive identity matching x's shape.
template <Arithmetic T>
T zero_like(const T& x) {
    return T::Zero(x.rows(), x.cols());
}

// Multiplicative identity matching x's shape.
template <Arithmetic T>
T ones_like(const T& x) {
    return T::Ones(x.rows(), x.cols());
}

// e^x, applied elementwise.
template <Arithmetic T>
T exp_of(const T& x) {
    return x.array().exp().matrix();
}

// max(x, 0), applied elementwise.
template <Arithmetic T>
T max_with_zero(const T& x) {
    using Scalar = typename T::Scalar;
    return x.cwiseMax(Scalar{0});
}

// 1 where x > 0, else 0 - applied elementwise.
template <Arithmetic T>
T positive_mask(const T& x) {
    using Scalar = typename T::Scalar;
    return (x.array() > Scalar{0}).template cast<Scalar>().matrix();
}

// Combines a local derivative with an upstream gradient during backward
// (elementwise/Hadamard product) - named separately from a plain
// cwiseProduct call for readability at backward-rule call sites.
template <Arithmetic T>
T chain_mul(const T& local, const T& upstream) {
    return local.cwiseProduct(upstream);
}

}  // namespace nanograd::core
