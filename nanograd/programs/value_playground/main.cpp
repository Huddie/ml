// Nanograd
// main.cpp
//
// Demonstrates calling ops directly via Op::apply(...) as an alternative to
// x.compute<Op>(...), and confirms both spellings produce the same graph.

#include "core/scalar.h"
#include "core/default_tape.h"
#include "core/ops.h"

#include <iostream>

int main() {
    using nanograd::core::Add;
    using nanograd::core::default_tape;
    using nanograd::core::Mul;
    using nanograd::core::Negate;
    using nanograd::core::scalar;
    using nanograd::core::Scalar;
    using nanograd::core::ScalarTape;
    using nanograd::core::Sigmoid;

    ScalarTape& tape = default_tape<Scalar>();

    Scalar a = tape.value(scalar(2.0));
    Scalar b = tape.value(scalar(-3.0));
    Scalar c = tape.value(scalar(10.0));

    // Equivalent spellings: operator overloads, x.compute<Op>(...), and
    // Op::apply(...) all record the same operation onto the tape.
    Scalar d = a * b + c;
    Scalar d_compute = a.compute<Mul>(b).compute<Add>(c);
    Scalar d_apply = Add::apply(Mul::apply(a, b), c);

    std::cout << "d          = " << d << '\n';
    std::cout << "d_compute  = " << d_compute << '\n';
    std::cout << "d_apply    = " << d_apply << '\n';
    std::cout << "---------" << '\n';

    Scalar e = Sigmoid::apply(d);
    Scalar f = Negate::apply(e);

    std::cout << "e = sigmoid(d) = " << e << '\n';
    std::cout << "f = -e         = " << f << '\n';
    std::cout << "---------" << '\n';

    f.backward();

    std::cout << "a = " << a << '\n';
    std::cout << "b = " << b << '\n';
    std::cout << "c = " << c << '\n';
    std::cout << "d = " << d << '\n';
    std::cout << "e = " << e << '\n';
    std::cout << "f = " << f << '\n';

    return 0;
}
