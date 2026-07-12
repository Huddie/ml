// Nanograd
// activation.h

#pragma once

#include "core/ops.h"
#include "nn/module.h"

namespace nanograd::nn {

// Thin Module wrappers around core's stateless activation ops, so they can
// sit in a Sequential next to Linear. Neither owns any parameters.
template <core::Arithmetic T>
class Sigmoid : public Module<T> {
public:
    core::Value<T> forward(const core::Value<T>& x) const override {
        return core::Sigmoid::apply(x);
    }
};

template <core::Arithmetic T>
class ReLU : public Module<T> {
public:
    core::Value<T> forward(const core::Value<T>& x) const override {
        return core::ReLU::apply(x);
    }
};

}  // namespace nanograd::nn
