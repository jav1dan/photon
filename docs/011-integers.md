# Integer kernels

`int` parameters read integer buffers of any type, and a backend
configured with an `IntegerType` stores `int` and `bool` results in that
type. Kernels may also mix `int` and `float` parameters; see
[mixed element types](type-system.md#mixed-element-types). Every element reaches
the kernel as a PHP int: UInt8 and UInt32 zero-extend, Int32 sign-extends,
and Int64 and UInt64 pass the 64-bit pattern unchanged. The result is
stored in the low bits of the element, as `IntegerType::wrap()` keeps them,
and a bool result is stored as 1 or 0. Int scalars broadcast as they do for
float maps.

```php
use Photon\Attributes\Kernel;
use Photon\u64;

#[Kernel]
function splitmix(int $seed): int
{
    $z = u64\add($seed, -7046029254386353131);
    $z = u64\mul($z ^ u64\shr($z, 30), -4658895280553007687);
    $z = u64\mul($z ^ u64\shr($z, 27), -7723592293110705685);
    return $z ^ u64\shr($z, 31);
}

$runtime = new Runtime(new CudaBackend(type: IntegerType::UInt64));
$random = $runtime->map('splitmix', $runtime->upload(range(0, 999)));
```

The CPU backend accepts the same type, `new CpuBackend(IntegerType::UInt64)`,
and runs the PHP functions. CUDA results match it bit for bit.

## Operators

Integer operators keep PHP semantics, so they never produce a float:

| Operator | Behaviour |
| --- | --- |
| `&`, `\|`, `^`, `~` | Bitwise on 64 bits. |
| `<<` | Shifts by 64 or more give 0. A negative shift raises an error. |
| `>>` | Arithmetic shift. Shifts by 64 or more give 0 or −1. A negative shift raises an error. |
| `%` | Sign of the dividend. A zero divisor raises an error. `PHP_INT_MIN % -1` is 0. |
| `intdiv()` | Truncates. A zero divisor and `intdiv(PHP_INT_MIN, -1)` raise errors. |
| `==`, `===`, `<`, `>`, … | Signed comparison. Use `u64\lt()` for unsigned order. |

The compound assignments `&=`, `|=`, `^=`, `<<=`, `>>=` and `%=` work on
int locals. Errors throw KernelExecutionException with PHP's message, and
CUDA adds "in CUDA kernel".

## Range analysis

PHP turns an int `+`, `-`, `*` or negation that overflows into a float,
which a GPU integer cannot represent. The compiler therefore tracks an
interval for every int value and accepts these operators only when the
result provably fits in 64 bits. Otherwise compilation fails with PHT2004.

Parameters start with their declared range or with the full int range:

| Attribute | Range |
| --- | --- |
| `#[UInt8]` | 0 through 255 |
| `#[UInt16]` | 0 through 65535 |
| `#[UInt32]` | 0 through 4294967295 |
| `#[Int32]` | −2147483648 through 2147483647 |
| `#[Range(min, max)]` | int literals `min` through `max` |

Literals, loop counters, `&` with a nonnegative mask, `|`, `^`, shifts by
known amounts, `%`, `intdiv()` and the wrapping functions narrow ranges.
Branches join the ranges of their paths, and loops repeat until ranges stop
changing, at most once per iteration, so a counter that adds 1 per
iteration stays within the iteration count. After 20,000 loop body
evaluations per kernel, ranges that keep growing widen to the full int
range.
Conditions of `if`, `elseif` and `?:` that compare an int variable with an
int expression, combined with `!`, `&&` and `||`, narrow the variable in
each branch, and a guard clause that returns narrows it for the rest of
the kernel:

```php
#[Kernel]
function square(int $x): int
{
    if ($x < -3037000499 || $x > 3037000499) {
        return -1;
    }
    return $x * $x; // $x lies within ±3037000499, so the product fits.
}
```

So
32-bit code can use plain operators as long as it masks:

```php
#[Kernel]
function mix(#[UInt32] int $a, #[UInt32] int $b): int
{
    for ($round = 0; $round < 20; ++$round) {
        $a = ($a + $b) & 0xFFFFFFFF;
        $b = ((($b << 7) | ($b >> 25)) & 0xFFFFFFFF) ^ $a;
    }
    return $a;
}
```

`$a * $b` for two `#[UInt32]` values can reach 2^64 and is rejected; mask
to 16 bits or call `u32\mul()` or `u64\mul()`.

A declared range is checked at run time: both backends throw
KernelExecutionException "Kernel argument outside its declared range"
when an argument lies outside it. CUDA skips the check when the buffer type
already implies the range, such as `#[UInt32]` on a UInt32 buffer.

Where no proof is possible, use the wrapping functions below. They are
also correct for signed 64-bit arithmetic, because two's complement
addition, subtraction and multiplication do not depend on the sign.

## Wrapping functions

The functions are plain PHP in `src/functions.php`, loaded by Composer.
Arguments use their low n bits, and results lie in [0, 2^n). The u64
functions read ints as unsigned and return the 64-bit pattern.

| Namespace | Functions |
| --- | --- |
| `Photon\u8` | `add`, `sub`, `mul`, `rotl`, `rotr` |
| `Photon\u32` | `add`, `sub`, `mul`, `mulhi`, `rotl`, `rotr` |
| `Photon\u64` | `add`, `sub`, `mul`, `mulhi`, `rotl`, `rotr`, `shr`, `lt` |
| `Photon\mod` | `add`, `sub`, `mul`, `pow` |
| `Photon\ct` | `select` |

- `mulhi` returns the high half of the double-width product.
- `rotl` and `rotr` rotate by the amount modulo the width, so negative
  amounts rotate the other way. CUDA uses funnel shifts for u32.
- `u64\shr` is a logical shift with the error rules of `>>`.
- `u64\lt` compares as unsigned and returns bool.
- `mod\add`, `mod\sub`, `mod\mul` and `mod\pow` take any nonzero UInt64
  modulus, including 2^64 − 2^32 + 1, and unreduced operands. The exponent
  of `pow` is read as UInt64. A zero modulus raises "Modulo by zero".
  They run a fixed sequence of 64-step double-and-add and square-and-multiply
  loops, so they are slow: about 8,000 modular additions per `pow`.
- `ct\select($condition, $a, $b)` returns `$a` when the condition holds and
  `$b` otherwise. CUDA computes it with a mask instead of a branch.

Import a namespace with `use Photon\u64;` and call `u64\add()`, or import
single functions with `use function Photon\u64\add;`.

`examples/crypto.php` uses `mod\pow` and the SplitMix64 kernel above, and
compares a sample of GPU results with the CPU backend.

## Limits

Integer buffers reduce, filter and compact on every backend; see
[reductions](009-reduce.md#integer-reductions). Arithmetic operators never
convert between ints and floats implicitly except where PHP does: an int
operand in float arithmetic, and comparisons of an int with a float.
