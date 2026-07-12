// Nanograd
// layer.h

#pragma once

#include "nn/linear.h"

#include <Eigen/Core>

namespace nanograd::nn {

// nn's modules are templated on core::Arithmetic T so they aren't tied to
// any one Eigen type, but in practice a layer's weights are a dynamically
// sized, double-valued matrix - this is that concrete choice, so callers
// don't need to spell out Linear<Eigen::MatrixXd> themselves.
using Matrix = Eigen::MatrixXd;
using Layer = Linear<Matrix>;

}  // namespace nanograd::nn
