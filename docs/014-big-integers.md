# Big integers

`Photon\Runtime\BigIntegers` works with unsigned integers of a fixed
width: a multiple of 64 bits from 64 to 4096. A buffer of big integers is
a UInt64 buffer that holds the little-endian 64-bit limbs of each integer
in turn, so it moves, releases and downloads like any other buffer.

## Values

`upload()` accepts nonnegative ints, decimal strings and 0x-prefixed hex
strings below 2^bits. `toHex()` returns lowercase 0x-prefixed hex and
`toDecimal()` decimal strings. `count()` returns the number of integers.

## Operations

Every operation works element by element and returns a new buffer. Each
operand holds the same number of integers or a single one, which every
element uses.

- `add`, `sub` and `mul` wrap modulo 2^bits; `mul` keeps the low bits.
- `modAdd`, `modSub` and `modMul` take a `Modulus` and operands below it,
  and return fully reduced results.
- `modPow($base, $exponent, $m)` takes a base below the modulus and any
  exponent below 2^bits.

An operand at or above the modulus raises KernelExecutionException.
`modulus()` accepts an odd value above 1, as RSA moduli and prime fields
are, and prepares its Montgomery context once: m, R^2 mod m and
-m^-1 mod 2^64 for R = 2^bits. Keep the Modulus for every operation with
that modulus.

## CUDA

Each operation is a generated map kernel for its limb count. A thread
computes one integer in local memory and writes its limbs. Per-element
operands are buffers; a single integer and the Montgomery context are
passed as tables, so they are read in place without copies.

Multiplication uses CIOS Montgomery multiplication on 64-bit limbs with
`__umul64hi`. The final subtraction, modular addition and subtraction
select their result with masks. `modPow` converts the base into
Montgomery form and runs a Montgomery ladder over all `bits` exponent
bits, swapping the two accumulators with masks, so every exponent costs
the same two multiplications per bit and no branch or memory address
depends on the base or the exponent. The check that operands are below
the modulus sets status 8 when it fails. Unlike `#[ConstantTime]`
kernels, these kernels have no PTX check.

On an RTX 3060, 4,096 2048-bit `modPow` calls with full-length exponents
take 0.37 s, about 11,000 per second.

## CPU backend

The CPU backend runs the same algorithms in PHP on 64-bit limbs with the
`Photon\u64` functions. `modPow` uses GMP or BCMath when either extension
is loaded, because the PHP ladder takes about 60 ms for a 256-bit
exponent; the result is unique, so it does not depend on the algorithm.
The CPU backend makes no constant-time claim.
