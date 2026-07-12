// Nanograd
// tape.h

#pragma once

#include "core/arithmetic.h"

#include <deque>
#include <functional>
#include <utility>
#include <vector>

namespace nanograd::core {

template <Arithmetic T>
class Value;

// Owns every graph node created during a computation over some Arithmetic
// payload type T. Value<T> stays a cheap, copyable handle (two raw
// pointers) into a Tape's arena instead of an individually heap-allocated,
// reference-counted object. Every Value<T> produced by a Tape must not
// outlive it.
//
// The graph is bipartite, mirroring how LLVM separates Values from
// Instructions (and how PyTorch separates Tensor from its grad_fn Node):
// a TensorData only stores state, and an Operation owns the rule for
// propagating gradient from its output back to its inputs.
template <Arithmetic T>
class Tape {
public:
    Tape() = default;

    Tape(const Tape&) = delete;
    Tape& operator=(const Tape&) = delete;
    Tape(Tape&&) = delete;
    Tape& operator=(Tape&&) = delete;

    // Defined in value.h, once Value<T> is a complete type.
    Value<T> value(T data);

private:
    friend class Value<T>;

    struct TensorData;

    struct Operation {
        std::vector<TensorData*> inputs;
        TensorData* output = nullptr;
        std::function<void()> backward = [] {};
    };

    struct TensorData {
        T data;
        T grad = zero_like(data);
        Operation* producer = nullptr;  // null for leaves
    };

    TensorData* make_leaf(T data) {
        tensors_.push_back(TensorData{.data = std::move(data)});
        return &tensors_.back();
    }

    Operation* make_operation(std::vector<TensorData*> inputs) {
        operations_.push_back(Operation{.inputs = std::move(inputs)});
        return &operations_.back();
    }

    TensorData* make_result(T data, Operation* producer) {
        tensors_.push_back(TensorData{.data = std::move(data), .producer = producer});
        producer->output = &tensors_.back();
        return &tensors_.back();
    }

    std::deque<TensorData> tensors_;
    std::deque<Operation> operations_;
};

}  // namespace nanograd::core
