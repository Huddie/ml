// Nanograd
// scalar.h

#pragma once

#include "core/value.h"

#include <Eigen/Core>

namespace nanograd::core {

// A "scalar" is just a 1x1 matrix - core's ops only support matrix-like T,
// so this is the representation, not a separate scalar code path.
using ScalarMatrix = Eigen::Matrix<double, 1, 1>;
using Scalar = Value<ScalarMatrix>;
using ScalarTape = Tape<ScalarMatrix>;

// Convenience for building a 1x1 leaf from a plain double, e.g.
// tape.value(scalar(2.0)) instead of spelling out ScalarMatrix::Constant(v).
inline ScalarMatrix scalar(double v) {
    return ScalarMatrix::Constant(v);
}

}  // namespace nanograd::core
