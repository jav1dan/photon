# Inspecting IR

Run `bin/photon inspect examples/norm.php calculate --ir` from a checkout.
The header lists the symbol, ordered parameter names and return type.
The body expresses square root over the sum of two products. Each variable
and arithmetic node carries its scalar type.

The immutable tree retains source positions for diagnostics. Cache keys
omit positions while keeping node kinds, operand order and types. The
[IR decision](003-ir.md) specifies lowering and the [generator](004-cuda.md)
translates these nodes into a multi-input CUDA kernel.
