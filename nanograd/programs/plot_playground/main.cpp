// Nanograd
// main.cpp
//
// Graphs activation functions' raw math (Op::forward), independent of the
// autodiff Tape/Value machinery, using Matplot++.

#include "core/ops.h"
#include "core/scalar.h"

#include <matplot/matplot.h>

#include <cstddef>
#include <vector>

int main() {
    using nanograd::core::ReLU;
    using nanograd::core::scalar;
    using nanograd::core::Sigmoid;

    std::vector<double> x = matplot::linspace(-6, 6, 400);
    std::vector<double> sigmoid_y(x.size());
    std::vector<double> relu_y(x.size());

    for (std::size_t i = 0; i < x.size(); ++i) {
        sigmoid_y[i] = Sigmoid::forward(scalar(x[i]))(0, 0);
        relu_y[i] = ReLU::forward(scalar(x[i]))(0, 0);
    }

    // A single multi-series plot() call (no hold()) avoids the gnuplot
    // "multiplot" bug we hit earlier, where sequential plot()+hold() calls
    // made it spin retrying an unsupported inline-data multiplot read.
    auto lines = matplot::plot(x, sigmoid_y, x, relu_y);
    lines[0]->line_width(2);
    lines[1]->line_width(2);
    matplot::legend({"sigmoid", "relu"});
    matplot::xlabel("x");
    matplot::ylabel("f(x)");
    matplot::title("Nanograd activation functions");

    matplot::save("activations.png");
    matplot::show();

    return 0;
}
