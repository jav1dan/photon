# Constant-time kernels

A constant-time kernel asks the compiler to prove that its CUDA code does
not branch on, index memory with, or divide secret data. Mark the secret
parameters with `#[Secret]`; the others are public:

```php
use Photon\Attributes\Kernel;
use Photon\Attributes\Secret;
use Photon\mod;

#[Kernel]
function exponent(int $base, #[Secret] int $exponent, int $modulus): int
{
    return mod\pow($base, $exponent, $modulus);
}
```

Or mark the kernel `#[ConstantTime]`, which makes every parameter secret,
and mark the public ones with `#[NotSecret]`:

```php
#[Kernel, ConstantTime]
function exponent(int $base, int $exponent, #[NotSecret] int $modulus): int
```

`#[NotSecret]` without `#[ConstantTime]` or a `#[Secret]` parameter is an
error, because it would have no effect.

## Source check

Values computed from a secret are secret, through locals, loops and
function calls. A called user function is checked at each call with the
parameters that receive secret arguments marked secret, and its result is
secret when any argument is. The frontend rejects, with diagnostics PHT5001 to PHT5003:

- `if` and `elseif` conditions that depend on a secret, and `&&` or `||`
  with a secret operand, because they short-circuit;
- `/`, `%`, `intdiv()` and float math functions with a secret operand,
  because their time depends on the operands;
- shifts by a secret amount, including `u64\shr`;
- a secret modulus in `Photon\mod` functions.

Use `Photon\ct\select($condition, $a, $b)` instead of a branch. Comparisons,
bitwise operators, rotations by any amount, the wrapping `u8`, `u32` and
`u64` functions, and float `+`, `-` and `*` are allowed on secrets. Loops
are always allowed: their bounds are literals. Each thread reads its own
buffer elements, and a `#[Table]` read must use a public index (PHT5004),
so addresses never depend on secrets. A secret table read at public
indexes yields secret values.

## PTX check

After NVRTC compiles the kernel, a taint analysis of the PTX repeats the
check on the generated code. It marks registers loaded from secret inputs,
follows them through every instruction, and fails compilation with
PHT4004 if it finds a branch on a secret predicate, a memory access at a
secret address or under a secret predicate, or a division or call with
secret operands. The source check is the main guarantee; the PTX check
confirms that code generation and NVRTC did not reintroduce a branch.
An ordinary `if` on a secret often compiles to a select, and a long one to
a branch, which the PTX check reports.

## What it does not cover

The guarantee is a property of the code that Photon generates, not of the
hardware. The driver translates PTX to machine code after the check, and
GPU timing also depends on caches, scheduling and other work on the
device. Treat it as protection against the branches and lookups that
leak secrets in ordinary code, not as a certified side-channel defence.

- The CPU backend runs the PHP function and makes no timing guarantee:
  PHP itself branches, allocates and converts.
- On CUDA, constant-time kernels run only as maps. Filters and fused
  map-reduce are rejected, because compaction and reduction combine values
  with data-dependent control flow.
- Transfers, kernel launches and errors are visible to the host: an error
  such as a zero public modulus is reported for the whole map.
