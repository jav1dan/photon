# Supported PHP

Declare a named function in a trusted local file with one argument-free
`#[Photon\Attributes\Kernel]` marker, plain required float parameters,
a float or bool return type and one final return. Integer backends take
int parameters and an int or bool return instead; see
[integer kernels](011-integers.md). A bool kernel is a
predicate for `filter()`. `map()` stores its result as 1.0 or 0.0.

```php
#[\Photon\Attributes\Kernel]
function guardedRatio(float $x, float $y): float
{
    $result = 0.0;
    if ($y !== 0.0) {
        $result = $x / $y;
    }
    return $result;
}
```

Use arithmetic, boolean expressions, branches, bounded non-nested for
loops and the [listed math functions](002-frontend.md#checked-subset).
Use local scalars for temporary values. Arrays, objects, references, global
state, arbitrary function calls and dynamic loop bounds are outside the
kernel language. Catch CompilationException for a diagnostic ID, source
file and line. See [type rules](type-system.md) for numeric restrictions.
