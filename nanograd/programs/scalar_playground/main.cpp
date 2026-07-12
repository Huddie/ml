// Nanograd
// main.cpp

#include "core/scalar.h"
#include "core/default_tape.h"

#include <iostream>

int main() {
    using nanograd::core::default_tape;
    using nanograd::core::scalar;
    using nanograd::core::Scalar;
    using nanograd::core::ScalarTape;

    ScalarTape& tape = default_tape<Scalar>();

    Scalar a = tape.value(scalar(2.0));
    Scalar b = tape.value(scalar(-3.0));
    Scalar c = tape.value(scalar(10.0));

    Scalar d = a * b + c;

    std::cout << "a = " << a << '\n';
    std::cout << "b = " << b << '\n';
    std::cout << "c = " << c << '\n';
    std::cout << "d = " << d << '\n';
    std::cout << "---------" << '\n';

    d.backward();

    std::cout << "a = " << a << '\n';
    std::cout << "b = " << b << '\n';
    std::cout << "c = " << c << '\n';
    std::cout << "d = " << d << '\n';

    return 0;
}
