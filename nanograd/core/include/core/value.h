// Nanograd
// value.h

#pragma once

#include "core/tape.h"
#include "core/ops.h"

#include <cassert>
#include <ostream>
#include <ranges>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace nanograd::core {

// A handle into a Tape's graph for some Arithmetic payload type T.
// Operations record the graph node's inputs and a chain-rule closure so
// that backward() can propagate gradients back through however the value
// was computed.
template <Arithmetic T>
class Value {
public:
    using ValueType = T;

    T value() const { return node_->data; }
    T grad() const { return node_->grad; }

    Value operator+(const Value& other) const { return compute<Add>(other); }
    Value operator-() const { return compute<Negate>(); }
    Value operator-(const Value& other) const { return *this + (-other); }
    Value operator*(const Value& other) const { return compute<Mul>(other); }

    // Applies an operation defined outside Value, e.g. x.compute<Sigmoid>() or
    // x.compute<Add>(y). Op must provide:
    //   static T forward(T a, T b, ...) -> the forward value
    //   static std::tuple<T, T, ...> backward(T a, T b, ..., T out, T dOut)
    //       -> each input's already-combined gradient contribution, in the
    //       same order as forward's arguments. dOut is the upstream gradient
    //       flowing into `out`; Op combines it itself (rather than handing
    //       the tape a "local factor" to multiply generically) because not
    //       every op has a diagonal Jacobian - e.g. MatMul's gradient is a
    //       full contraction (dOut * B^T), not an elementwise product.
    template <typename Op, typename... Rest>
    Value compute(const Rest&... others) const {
        (assert(tape_ == others.tape_ && "Value operands must belong to the same Tape"), ...);

        auto* op = tape_->make_operation({node_, others.node_...});
        T out = Op::forward(node_->data, others.node_->data...);
        auto* result = tape_->make_result(out, op);

        op->backward = [op, x = node_->data, ...rest = others.node_->data, out] {
            auto grads = Op::backward(x, rest..., out, op->output->grad);
            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                ((op->inputs[Is]->grad += std::get<Is>(grads)), ...);
            }(std::make_index_sequence<std::tuple_size_v<decltype(grads)>>{});
        };

        return Value(tape_, result);
    }

    void backward() {
        using Node = typename Tape<T>::TensorData;

        std::vector<Node*> topological_order;
        std::unordered_set<Node*> visited;

        auto visit = [&](Node* node, auto&& visit_self) -> void {
            if (!visited.insert(node).second) {
                return;
            }
            if (node->producer) {
                for (auto* input : node->producer->inputs) {
                    visit_self(input, visit_self);
                }
            }
            topological_order.push_back(node);
        };
        visit(node_, visit);

        node_->grad = ones_like(node_->data);
        for (auto* node : topological_order | std::views::reverse) {
            if (node->producer) {
                node->producer->backward();
            }
        }
    }

    friend std::ostream& operator<<(std::ostream& os, const Value& value) {
        return os << "Value(value=" << value.value() << ", grad=" << value.grad() << ")";
    }

private:
    friend class Tape<T>;

    Value(Tape<T>* tape, typename Tape<T>::TensorData* node) : tape_(tape), node_(node) {}

    Tape<T>* tape_;
    typename Tape<T>::TensorData* node_;
};

// Defined here, not in tape.h, because it needs Value<T> to be a complete
// type.
template <Arithmetic T>
Value<T> Tape<T>::value(T data) {
    return Value<T>(this, make_leaf(std::move(data)));
}

}  // namespace nanograd::core