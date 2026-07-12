// Nanograd
// module.h

#pragma once

#include "core/value.h"

#include <vector>

namespace nanograd::nn {

// The contract every layer satisfies: consumes and produces a single
// Value<T>, and exposes whatever leaves it owns so an optimizer can update
// them later. Linear owns weight/bias; activations (Sigmoid, ReLU) return
// none. Sequential composes Modules behind this same contract.
template <core::Arithmetic T>
class Module {
public:
    virtual ~Module() = default;

    virtual core::Value<T> forward(const core::Value<T>& x) const = 0;

    // Most components own no parameters (e.g. activations); Linear overrides this.
    virtual std::vector<core::Value<T>> parameters() const { return {}; }
};

}  // namespace nanograd::nn
