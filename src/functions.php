<?php

/**
 * Integer intrinsics for kernels. Each function is plain PHP that runs on
 * the CPU backend and compiles to one or a few instructions on CUDA, with
 * the same result bit for bit. No function returns a float: arithmetic
 * wraps modulo 2^n instead of overflowing.
 *
 * Arguments use their low n bits, so u32\add(-1, 1) is 0. UInt64 values are
 * the 64-bit pattern of a PHP int: u64 functions treat the int as unsigned,
 * and the result from 2^63 upward is the negative int with the same bits.
 * The u64 add, sub and mul functions are therefore also wrapping signed
 * 64-bit arithmetic.
 */

declare(strict_types=1);

namespace Photon\u8 {
    /** ($a + $b) mod 2^8. */
    function add(int $a, int $b): int
    {
        return (($a & 0xFF) + ($b & 0xFF)) & 0xFF;
    }

    /** ($a - $b) mod 2^8. */
    function sub(int $a, int $b): int
    {
        return (($a & 0xFF) - ($b & 0xFF)) & 0xFF;
    }

    /** ($a * $b) mod 2^8. */
    function mul(int $a, int $b): int
    {
        return (($a & 0xFF) * ($b & 0xFF)) & 0xFF;
    }

    /** Rotate the low 8 bits left by $n mod 8. */
    function rotl(int $x, int $n): int
    {
        $x &= 0xFF;
        $n &= 7;
        return (($x << $n) | ($x >> (8 - $n))) & 0xFF;
    }

    /** Rotate the low 8 bits right by $n mod 8. */
    function rotr(int $x, int $n): int
    {
        return rotl($x, 8 - ($n & 7));
    }
}

namespace Photon\u32 {
    /** ($a + $b) mod 2^32. */
    function add(int $a, int $b): int
    {
        return (($a & 0xFFFFFFFF) + ($b & 0xFFFFFFFF)) & 0xFFFFFFFF;
    }

    /** ($a - $b) mod 2^32. */
    function sub(int $a, int $b): int
    {
        return (($a & 0xFFFFFFFF) - ($b & 0xFFFFFFFF)) & 0xFFFFFFFF;
    }

    /** ($a * $b) mod 2^32. */
    function mul(int $a, int $b): int
    {
        $a &= 0xFFFFFFFF;
        $b &= 0xFFFFFFFF;
        // 16-bit halves of $a keep every partial product below 2^48.
        return ((($a & 0xFFFF) * $b) + (((($a >> 16) * $b) & 0xFFFF) << 16)) & 0xFFFFFFFF;
    }

    /** High 32 bits of the 64-bit product of the low 32 bits of $a and $b. */
    function mulhi(int $a, int $b): int
    {
        $a &= 0xFFFFFFFF;
        $b &= 0xFFFFFFFF;
        return ((($a & 0xFFFF) * $b >> 16) + ($a >> 16) * $b) >> 16;
    }

    /** Rotate the low 32 bits left by $n mod 32. */
    function rotl(int $x, int $n): int
    {
        $x &= 0xFFFFFFFF;
        $n &= 31;
        return (($x << $n) | ($x >> (32 - $n))) & 0xFFFFFFFF;
    }

    /** Rotate the low 32 bits right by $n mod 32. */
    function rotr(int $x, int $n): int
    {
        $x &= 0xFFFFFFFF;
        $n &= 31;
        return (($x >> $n) | ($x << (32 - $n))) & 0xFFFFFFFF;
    }
}

namespace Photon\u64 {
    use Photon\u32;

    /** ($a + $b) mod 2^64. */
    function add(int $a, int $b): int
    {
        $low = ($a & 0xFFFFFFFF) + ($b & 0xFFFFFFFF);
        $high = (($a >> 32) & 0xFFFFFFFF) + (($b >> 32) & 0xFFFFFFFF) + ($low >> 32);
        // A shift moves bits without overflowing to float.
        return (($high & 0xFFFFFFFF) << 32) | ($low & 0xFFFFFFFF);
    }

    /** ($a - $b) mod 2^64. */
    function sub(int $a, int $b): int
    {
        $low = ($a & 0xFFFFFFFF) - ($b & 0xFFFFFFFF);
        $high = (($a >> 32) & 0xFFFFFFFF) - (($b >> 32) & 0xFFFFFFFF) + ($low >> 32);
        return (($high & 0xFFFFFFFF) << 32) | ($low & 0xFFFFFFFF);
    }

    /** ($a * $b) mod 2^64. */
    function mul(int $a, int $b): int
    {
        [$a1, $a0] = [($a >> 32) & 0xFFFFFFFF, $a & 0xFFFFFFFF];
        [$b1, $b0] = [($b >> 32) & 0xFFFFFFFF, $b & 0xFFFFFFFF];
        $cross = (u32\mulhi($a0, $b0) + u32\mul($a0, $b1) + u32\mul($a1, $b0)) & 0xFFFFFFFF;
        return ($cross << 32) | u32\mul($a0, $b0);
    }

    /** High 64 bits of the unsigned 128-bit product of $a and $b. */
    function mulhi(int $a, int $b): int
    {
        [$a1, $a0] = [($a >> 32) & 0xFFFFFFFF, $a & 0xFFFFFFFF];
        [$b1, $b0] = [($b >> 32) & 0xFFFFFFFF, $b & 0xFFFFFFFF];
        // Bits 32 to 63 of the product, plus their carry into bit 64.
        $middle = u32\mulhi($a0, $b0) + u32\mul($a1, $b0) + u32\mul($a0, $b1);
        $low = u32\mul($a1, $b1) + u32\mulhi($a1, $b0) + u32\mulhi($a0, $b1) + ($middle >> 32);
        $high = u32\mulhi($a1, $b1) + ($low >> 32);
        return (($high & 0xFFFFFFFF) << 32) | ($low & 0xFFFFFFFF);
    }

    /**
     * Logical right shift: zeros enter from the left. Like PHP shifts, a
     * shift by 64 or more gives 0, and a negative shift throws.
     */
    function shr(int $x, int $n): int
    {
        if ($n < 0) {
            throw new \ArithmeticError('Bit shift by negative number');
        }
        if ($n >= 64) {
            return 0;
        }
        return $n === 0 ? $x : ($x >> $n) & (PHP_INT_MAX >> ($n - 1));
    }

    /** Rotate left by $n mod 64. */
    function rotl(int $x, int $n): int
    {
        $n &= 63;
        return $n === 0 ? $x : ($x << $n) | shr($x, 64 - $n);
    }

    /** Rotate right by $n mod 64. */
    function rotr(int $x, int $n): int
    {
        return rotl($x, 64 - ($n & 63));
    }

    /** Unsigned $a < $b. */
    function lt(int $a, int $b): bool
    {
        return ($a ^ PHP_INT_MIN) < ($b ^ PHP_INT_MIN);
    }
}

namespace Photon\mod {
    use Photon\u64;

    /**
     * Modular arithmetic on unsigned 64-bit values. The modulus is any
     * nonzero UInt64, so moduli such as 2^64 - 2^32 + 1 work. Operands need
     * not be reduced. Results lie in [0, $m) as UInt64 values. A zero
     * modulus throws DivisionByZeroError. Each function runs a fixed
     * sequence of operations whatever the operands.
     */
    function add(int $a, int $b, int $m): int
    {
        return sum(reduce($a, $m), reduce($b, $m), $m);
    }

    /** ($a - $b) mod $m. */
    function sub(int $a, int $b, int $m): int
    {
        $a = reduce($a, $m);
        $b = reduce($b, $m);
        // $a + ($m - $b), where $m - $b lies in (0, $m].
        return sum($a, reduce(u64\sub($m, $b), $m), $m);
    }

    /** ($a * $b) mod $m. */
    function mul(int $a, int $b, int $m): int
    {
        $a = reduce($a, $m);
        $result = 0;
        // Double and add over the 64 bits of $b, most significant first.
        for ($bit = 63; $bit >= 0; --$bit) {
            $result = sum($result, $result, $m);
            $result = select((($b >> $bit) & 1) === 1, sum($result, $a, $m), $result);
        }
        return $result;
    }

    /** $base ** $exponent mod $m, with the exponent read as UInt64. */
    function pow(int $base, int $exponent, int $m): int
    {
        $base = reduce($base, $m);
        $result = reduce(1, $m);
        // Square and multiply over the 64 bits of the exponent.
        for ($bit = 63; $bit >= 0; --$bit) {
            $result = mul($result, $result, $m);
            $result = select((($exponent >> $bit) & 1) === 1, mul($result, $base, $m), $result);
        }
        return $result;
    }

    /**
     * @internal
     * Reduce any UInt64 modulo $m, one bit at a time.
     */
    function reduce(int $a, int $m): int
    {
        if ($m === 0) {
            throw new \DivisionByZeroError('Modulo by zero');
        }
        $result = 0;
        for ($bit = 63; $bit >= 0; --$bit) {
            $result = sum($result, $result, $m);
            $result = sum($result, ($a >> $bit) & 1, $m);
        }
        return $result;
    }

    /**
     * @internal
     * Add two values below $m modulo $m.
     */
    function sum(int $a, int $b, int $m): int
    {
        // $a + $b >= $m exactly when $a >= $m - $b. Both sides stay below 2^64.
        $gap = u64\sub($m, $b);
        return select(!u64\lt($a, $gap), u64\sub($a, $gap), u64\add($a, $b));
    }

    /** @internal */
    function select(bool $condition, int $a, int $b): int
    {
        return $condition ? $a : $b;
    }
}

namespace Photon\ct {
    /**
     * $condition ? $a : $b. CUDA compiles it without a branch. The CPU
     * backend makes no timing guarantee.
     */
    function select(bool $condition, int $a, int $b): int
    {
        return $condition ? $a : $b;
    }
}
