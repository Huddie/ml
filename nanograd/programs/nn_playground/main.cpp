// Nanograd
// main.cpp
//
// Smoke test for nn::Module/Sequential: a 2-layer MLP (Linear -> ReLU ->
// Linear), forward + backward through the whole chain.

#include "core/default_tape.h"
#include "nn/activation.h"
#include "nn/layer.h"
#include "nn/sequential.h"

#include <iostream>
#include <memory>
#include <vector>

int main() {
    using nanograd::core::default_tape;
    using nanograd::core::Tape;
    using nanograd::core::Value;
    using nanograd::nn::Layer;
    using nanograd::nn::Matrix;
    using nanograd::nn::Module;
    using nanograd::nn::ReLU;
    using nanograd::nn::Sequential;

    Tape<Matrix>& tape = default_tape<Matrix>();

    std::vector<std::unique_ptr<Module<Matrix>>> modules;
    modules.push_back(std::make_unique<Layer>(tape, /*in_features=*/3, /*out_features=*/4));
    modules.push_back(std::make_unique<ReLU<Matrix>>());
    modules.push_back(std::make_unique<Layer>(tape, /*in_features=*/4, /*out_features=*/2));
    Sequential<Matrix> mlp(std::move(modules));

    Matrix x_data(3, 1);
    x_data << 1.0, 2.0, -1.0;
    Value<Matrix> x = tape.value(x_data);
    Value<Matrix> y = mlp.forward(x);

    std::cout << "parameters = " << mlp.parameters().size() << '\n';
    std::cout << "---------" << '\n';
    std::cout << "y = " << y << '\n';

    y.backward();

    std::cout << "---------" << '\n';
    for (std::size_t i = 0; i < mlp.parameters().size(); ++i) {
        std::cout << "param[" << i << "].grad =\n" << mlp.parameters()[i].grad() << '\n';
    }

    return 0;
}
