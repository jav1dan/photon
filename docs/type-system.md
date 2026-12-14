# Type system

Inputs and outputs use Float64. Boolean locals and conditions stay boolean.
Int64 supports integer literals and loop counters. An integer operand in
floating arithmetic is converted explicitly in IR. Use 2.0 instead of 2
when a floating result is required. Integer-only arithmetic and implicit
truthiness are rejected.

A local must have the same type at every assignment. After an if statement
it must be defined on every path before it can be read. In guardedRatio
in the [language guide](supported-php.md), initializing result before the
branch establishes a value even when the denominator is zero.

The [frontend decision](002-frontend.md) details name and flow checks.
GPU and CPU implementations of transcendental functions can differ in
rounding. The [validation protocol](benchmark-methodology.md) specifies
the tolerance for finite results.
