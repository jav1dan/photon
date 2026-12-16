# Supported PHP

Declare a named function in a trusted local file with one argument-free
`#[Photon\Attributes\Kernel]` marker, plain required float or int
parameters, a float, int or bool return type and a return at the end of
every path. Guard clauses may return early. Int
parameters read integer buffers and float parameters floating-point
buffers; see [integer kernels](011-integers.md) and
[mixed element types](type-system.md#mixed-element-types). A bool kernel
is a predicate for `filter()`. `map()` stores its result as 1 or 0 in the
output type.

```php
#[\Photon\Attributes\Kernel]
function clamp01(float $x): float
{
    if ($x < 0.0) {
        return 0.0;
    }
    return $x > 1.0 ? 1.0 : $x;
}
```

Use arithmetic, boolean expressions, branches, early returns, the ternary
operator `?:` with a bool condition, bounded non-nested for
loops and the [listed math functions](002-frontend.md#checked-subset).
Use local scalars for temporary values. An `array` parameter with
`#[Table(type)]` is a read-only lookup table that the kernel reads as
`$table[$index]` with an int index; see [lookup tables](type-system.md#lookup-tables).
Other arrays, objects, references, global state, arbitrary function calls
and dynamic loop bounds are outside the kernel language. Catch CompilationException for a diagnostic ID, source
file and line. See [type rules](type-system.md) for numeric restrictions.
