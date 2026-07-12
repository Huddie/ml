// Nanograd
// linear.h

#pragma once

#include "core/ops.h"
#include "core/value.h"
#include "nn/module.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace nanograd::nn {

// A fully-connected layer: forward(x) = W * x + b, where x is an
// (in_features x 1) column vector and W is (out_features x in_features).
//
// Owns its weight and bias as single matrix-valued leaves on the Tape passed
// at construction, so forward is one MatMul + one Add over the whole layer -
// leveraging Eigen's linear algebra - instead of a per-weight scalar
// multiply-add.
template <core::Arithmetic T>
class Linear : public Module<T> {
public:
    Linear(core::Tape<T>& tape, std::size_t in_features, std::size_t out_features)
        : weight_(tape.value(random_weight(in_features, out_features))),
          bias_(tape.value(T::Zero(out_features, 1))) {}

    // x must be an (in_features() x 1) column vector; returns an
    // (out_features() x 1) column vector.
    core::Value<T> forward(const core::Value<T>& x) const override {
        return weight_.template compute<core::MatMul>(x).template compute<core::Add>(bias_);
    }

    // The weight and bias Values owned by this layer.
    std::vector<core::Value<T>> parameters() const override { return {weight_, bias_}; }

    std::size_t in_features() const { return weight_.value().cols(); }
    std::size_t out_features() const { return weight_.value().rows(); }

private:
    static T random_weight(std::size_t in_features, std::size_t out_features) {
        using Scalar = typename T::Scalar;
        Scalar bound = Scalar{1} / std::sqrt(static_cast<Scalar>(in_features));
        return T::Random(static_cast<Eigen::Index>(out_features), static_cast<Eigen::Index>(in_features)) * bound;
    }

    core::Value<T> weight_;
    core::Value<T> bias_;
};

}  // namespace nanograd::nn
