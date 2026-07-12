// Nanograd
// sequential.h

#pragma once

#include "core/value.h"
#include "nn/module.h"

#include <memory>
#include <utility>
#include <vector>

namespace nanograd::nn {

// Chains a fixed list of Modules end to end: each one's output feeds the
// next one's input. Owns them via unique_ptr so Linear, Sigmoid, ReLU, etc.
// can be mixed freely in one list.
template <core::Arithmetic T>
class Sequential : public Module<T> {
public:
    explicit Sequential(std::vector<std::unique_ptr<Module<T>>> modules) : modules_(std::move(modules)) {}

    core::Value<T> forward(const core::Value<T>& x) const override {
        core::Value<T> out = x;
        for (const auto& module : modules_) {
            out = module->forward(out);
        }
        return out;
    }

    std::vector<core::Value<T>> parameters() const override {
        std::vector<core::Value<T>> params;
        for (const auto& module : modules_) {
            auto module_params = module->parameters();
            params.insert(params.end(), module_params.begin(), module_params.end());
        }
        return params;
    }

private:
    std::vector<std::unique_ptr<Module<T>>> modules_;
};

}  // namespace nanograd::nn
