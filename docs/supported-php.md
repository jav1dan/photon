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
operator `?:` with a bool condition, bounded for loops, which may nest, casts to float, int and bool,
loops and the [listed math functions](002-frontend.md#checked-subset).
Use local scalars for temporary values. An `array` parameter with
`#[Table(type)]` is a read-only lookup table that the kernel reads as
`$table[$index]` with an int index; see [lookup tables](type-system.md#lookup-tables).
Kernels may call your own functions; see [calling functions](#calling-functions).
An int parameter marked `#[Row]` or `#[Column]` receives the position of
the element instead of an argument; see [row and column indexes](015-matrices.md#row-and-column-indexes).
Other arrays, objects, references, global state, calls of other functions
and dynamic loop bounds are outside the kernel language. Catch CompilationException for a diagnostic ID, source
file and line. See [type rules](type-system.md) for numeric restrictions.

## Calling functions

A kernel may call plain PHP functions, which follow the kernel rules:
float or int parameters without attributes or defaults, a float, int or
bool return type and a return at the end of every path. They may call
math functions, intrinsics and each other, but not themselves, directly or
in a cycle. A `#[Kernel]` function can be called too.

```php
function lerp(float $a, float $b, float $t): float
{
    return $a + ($b - $a) * $t;
}

#[Kernel]
function fade(float $x, float $from, float $to): float
{
    return lerp($from, $to, max(0.0, min(1.0, $x)));
}
```

Names resolve as PHP resolves them: the namespaced function first, then
the global one. A function in another file must be loaded, by `require`
or the Composer `files` autoloader, when the kernel compiles; the
`photon inspect` and `photon compile` commands only see functions declared
in the kernel's own file. An int argument converts to a float parameter,
as in PHP; other arguments must match the parameter type.

On CUDA each called function becomes an inline device function. The range
analysis and the [constant-time checks](012-constant-time.md) examine the
function at each call with the ranges and secrecy of its arguments, so a
function that squares its argument compiles when every call passes a
narrow enough value. The cache key covers the called functions, so
changing one recompiles the kernels that call it.
