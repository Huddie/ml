// Nanograd
// default_tape.h

#pragma once

#include "core/tape.h"

namespace nanograd::core {

namespace detail {

// The single canonical singleton for a given Arithmetic payload type. Both
// default_tape() overloads below route through this rather than declaring
// their own function-local static, so that requesting the tape by its
// payload type directly (default_tape<double>()) or by a differentiable
// value type built on that payload (default_tape<Scalar>()) resolve to the
// same Tape instance instead of each getting their own.
template <Arithmetic T>
Tape<T>& tape_for() {
    static Tape<T> tape;
    return tape;
}

}  // namespace detail

// An opt-in convenience for callers that don't want to own a Tape<T>
// themselves (playgrounds, quick scripts). Prefer an explicit, caller-owned
// Tape<T> for anything that runs many iterations: values and operations
// recorded here are never freed, since the tape itself never goes out of
// scope.
template <Arithmetic T>
Tape<T>& default_tape() {
    return detail::tape_for<T>();
}

// Overload for a differentiable value type (e.g. Scalar) rather than its
// underlying payload type, so default_tape<Scalar>() and
// default_tape<double>() are interchangeable spellings of the same tape.
template <typename T>
    requires (!Arithmetic<T>) && requires { typename T::ValueType; }
Tape<typename T::ValueType>& default_tape() {
    return detail::tape_for<typename T::ValueType>();
}

}  // namespace nanograd::core
