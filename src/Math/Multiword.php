<?php

declare(strict_types=1);

namespace Photon\Math;

use function Photon\u64\add;
use function Photon\u64\lt;
use function Photon\u64\mul;
use function Photon\u64\mulhi;
use function Photon\u64\sub;

/**
 * @internal Fixed-width unsigned integers as little-endian lists of 64-bit
 * limbs, each the bit pattern of a PHP int. These are the CPU versions of
 * the CUDA multiword kernels and use the same algorithms: CIOS Montgomery
 * multiplication and a Montgomery ladder for exponentiation. Results of the
 * modular functions are fully reduced, so they are unique.
 */
final class Multiword
{
    /**
     * a * b + c + carry, returning the low limb and leaving the high limb in carry.
     */
    public static function mac(int $a, int $b, int $c, int &$carry): int
    {
        $low = mul($a, $b);
        $high = mulhi($a, $b);
        $low = add($low, $c);
        $high = add($high, lt($low, $c) ? 1 : 0);
        $low = add($low, $carry);
        $high = add($high, lt($low, $carry) ? 1 : 0);
        $carry = $high;
        return $low;
    }

    /**
     * @param list<int> $a
     * @param list<int> $b
     * @return list<int>
     */
    public static function add(array $a, array $b, bool &$carry = false): array
    {
        $out = [];
        $c = 0;
        foreach ($a as $k => $x) {
            $s = add($x, $b[$k]);
            $first = lt($s, $x);
            $t = add($s, $c);
            $c = $first || lt($t, $s) ? 1 : 0;
            $out[] = $t;
        }
        $carry = $c === 1;
        return $out;
    }

    /**
     * @param list<int> $a
     * @param list<int> $b
     * @return list<int>
     */
    public static function sub(array $a, array $b, bool &$borrow = false): array
    {
        $out = [];
        $c = 0;
        foreach ($a as $k => $x) {
            $d = sub($x, $b[$k]);
            $first = lt($x, $b[$k]);
            $out[] = sub($d, $c);
            $c = $first || lt($d, $c) ? 1 : 0;
        }
        $borrow = $c === 1;
        return $out;
    }

    /**
     * Low limbs of the product.
     *
     * @param list<int> $a
     * @param list<int> $b
     * @return list<int>
     */
    public static function mul(array $a, array $b): array
    {
        $limbs = count($a);
        $t = array_fill(0, $limbs, 0);
        for ($i = 0; $i < $limbs; ++$i) {
            $c = 0;
            for ($j = 0; $i + $j < $limbs; ++$j) {
                $t[$i + $j] = self::mac($a[$j], $b[$i], $t[$i + $j], $c);
            }
        }
        return array_values($t);
    }

    /**
     * @param list<int> $a
     * @param list<int> $b
     */
    public static function less(array $a, array $b): bool
    {
        $borrow = false;
        self::sub($a, $b, $borrow);
        return $borrow;
    }

    /**
     * a * b / R mod m for R = 2^(64 * limbs), with a and b below m.
     *
     * @param list<int> $a
     * @param list<int> $b
     * @param list<int> $m
     * @return list<int>
     */
    public static function montgomery(array $a, array $b, array $m, int $inverse): array
    {
        $limbs = count($m);
        $t = array_fill(0, $limbs + 2, 0);
        for ($i = 0; $i < $limbs; ++$i) {
            $c = 0;
            for ($j = 0; $j < $limbs; ++$j) {
                $t[$j] = self::mac($a[$j], $b[$i], $t[$j], $c);
            }
            $s = add($t[$limbs], $c);
            $t[$limbs + 1] = lt($s, $c) ? 1 : 0;
            $t[$limbs] = $s;
            $q = mul($t[0], $inverse);
            $c = 0;
            self::mac($q, $m[0], $t[0], $c);
            for ($j = 1; $j < $limbs; ++$j) {
                $t[$j - 1] = self::mac($q, $m[$j], $t[$j], $c);
            }
            $s = add($t[$limbs], $c);
            $t[$limbs - 1] = $s;
            $t[$limbs] = add($t[$limbs + 1], lt($s, $c) ? 1 : 0);
        }
        $value = array_slice($t, 0, $limbs);
        $borrow = false;
        $reduced = self::sub($value, $m, $borrow);
        return $t[$limbs] !== 0 || !$borrow ? $reduced : $value;
    }

    /**
     * @param list<int> $a
     * @param list<int> $b
     * @param list<int> $m
     * @return list<int>
     */
    public static function modAdd(array $a, array $b, array $m): array
    {
        $carry = false;
        $sum = self::add($a, $b, $carry);
        $borrow = false;
        $reduced = self::sub($sum, $m, $borrow);
        return $carry || !$borrow ? $reduced : $sum;
    }

    /**
     * @param list<int> $a
     * @param list<int> $b
     * @param list<int> $m
     * @return list<int>
     */
    public static function modSub(array $a, array $b, array $m): array
    {
        $borrow = false;
        $difference = self::sub($a, $b, $borrow);
        return $borrow ? self::add($difference, $m) : $difference;
    }

    /**
     * The Montgomery context of an odd modulus above 1: -m^-1 mod 2^64 and
     * R^2 mod m.
     *
     * @param list<int> $m
     * @return array{int, list<int>}
     */
    public static function context(array $m): array
    {
        // Newton's iteration doubles the correct low bits of the inverse.
        $inverse = 1;
        for ($k = 0; $k < 6; ++$k) {
            $inverse = mul($inverse, sub(2, mul($m[0], $inverse)));
        }
        $two = array_fill(0, count($m), 0);
        $two[0] = 2;
        $exponent = array_fill(0, count($m), 0);
        $exponent[0] = 128 * count($m);
        $square = self::fastPow($two, $exponent, $m);
        if ($square === null) {
            $square = array_fill(0, count($m), 0);
            $square[0] = 1;
            // 1 < m, so doubling 2 * 64 * limbs times gives R^2 mod m.
            for ($k = 0; $k < 128 * count($m); ++$k) {
                $square = self::modAdd($square, $square, $m);
            }
        }
        return [sub(0, $inverse), $square];
    }

    /**
     * @param list<int> $a
     * @param list<int> $b
     * @param list<int> $m
     * @param list<int> $square R^2 mod m.
     * @return list<int>
     */
    public static function modMul(array $a, array $b, array $m, int $inverse, array $square): array
    {
        return self::montgomery(self::montgomery($a, $b, $m, $inverse), $square, $m, $inverse);
    }

    /**
     * A Montgomery ladder over every exponent bit, as the CUDA kernel runs it.
     *
     * @param list<int> $base
     * @param list<int> $exponent
     * @param list<int> $m
     * @param list<int> $square
     * @return list<int>
     */
    public static function modPow(array $base, array $exponent, array $m, int $inverse, array $square): array
    {
        $one = array_fill(0, count($m), 0);
        $one[0] = 1;
        $x0 = self::montgomery($one, $square, $m, $inverse);
        $x1 = self::montgomery($base, $square, $m, $inverse);
        for ($bit = 64 * count($m) - 1; $bit >= 0; --$bit) {
            if ((($exponent[$bit >> 6] >> ($bit & 63)) & 1) === 1) {
                [$x0, $x1] = [$x1, $x0];
            }
            $x1 = self::montgomery($x0, $x1, $m, $inverse);
            $x0 = self::montgomery($x0, $x0, $m, $inverse);
            if ((($exponent[$bit >> 6] >> ($bit & 63)) & 1) === 1) {
                [$x0, $x1] = [$x1, $x0];
            }
        }
        return self::montgomery($x0, $one, $m, $inverse);
    }

    /**
     * base^exponent mod m with GMP or BCMath when either is loaded. The
     * result is unique, so it equals modPow(). Null without either.
     *
     * @param list<int> $base
     * @param list<int> $exponent
     * @param list<int> $m
     * @return list<int>|null
     */
    public static function fastPow(array $base, array $exponent, array $m): ?array
    {
        [$b, $e, $n] = [self::decimal($base), self::decimal($exponent), self::decimal($m)];
        $result = match (true) {
            function_exists('gmp_powm') => gmp_strval(gmp_powm($b, $e, $n)),
            function_exists('bcpowmod') => bcpowmod($b, $e, $n),
            default => null,
        };
        return $result === null ? null : self::parse($result, count($m));
    }

    /**
     * Parse a nonnegative int, decimal string or 0x-prefixed hex string.
     *
     * @return list<int>|null The limbs, or null when the value does not fit.
     */
    public static function parse(int|string $value, int $limbs): ?array
    {
        $out = array_fill(0, $limbs, 0);
        if (is_int($value)) {
            if ($value < 0) {
                return null;
            }
            $out[0] = $value;
            return $out;
        }
        if (preg_match('/^0x([0-9a-f]+)$/iD', $value, $hex) === 1) {
            $digits = ltrim($hex[1], '0');
            if (strlen($digits) > 16 * $limbs) {
                return null;
            }
            $digits = str_pad($digits, 16 * $limbs, '0', STR_PAD_LEFT);
            for ($k = 0; $k < $limbs; ++$k) {
                $out[$limbs - 1 - $k] = (int) hexdec(substr($digits, 16 * $k, 8)) << 32 | (int) hexdec(substr($digits, 16 * $k + 8, 8));
            }
            return array_values($out);
        }
        if (preg_match('/^[0-9]+$/D', $value) !== 1) {
            return null;
        }
        // Accumulate nine decimal digits at a time in 32-bit halves.
        $halves = array_fill(0, 2 * $limbs, 0);
        $digits = ltrim($value, '0');
        $first = strlen($digits) % 9 ?: 9;
        for ($at = 0; $at < strlen($digits); $at += $at === 0 ? $first : 9) {
            $chunk = substr($digits, $at, $at === 0 ? $first : 9);
            $carry = (int) $chunk;
            $scale = 10 ** strlen($chunk);
            foreach ($halves as $k => $half) {
                $product = $half * $scale + $carry;
                $halves[$k] = $product & 0xFFFFFFFF;
                $carry = $product >> 32;
            }
            if ($carry !== 0) {
                return null;
            }
        }
        for ($k = 0; $k < $limbs; ++$k) {
            $out[$k] = $halves[2 * $k + 1] << 32 | $halves[2 * $k];
        }
        return array_values($out);
    }

    /** @param list<int> $limbs */
    public static function hex(array $limbs): string
    {
        $text = '';
        foreach (array_reverse($limbs) as $limb) {
            $text .= sprintf('%016x', $limb);
        }
        return '0x' . (ltrim($text, '0') ?: '0');
    }

    /** @param list<int> $limbs */
    public static function decimal(array $limbs): string
    {
        $halves = [];
        foreach ($limbs as $limb) {
            $halves[] = $limb & 0xFFFFFFFF;
            $halves[] = ($limb >> 32) & 0xFFFFFFFF;
        }
        $chunks = [];
        while (array_filter($halves) !== []) {
            $remainder = 0;
            for ($k = count($halves) - 1; $k >= 0; --$k) {
                $current = $remainder << 32 | $halves[$k];
                $halves[$k] = intdiv($current, 1_000_000_000);
                $remainder = $current % 1_000_000_000;
            }
            $chunks[] = $remainder;
        }
        if ($chunks === []) {
            return '0';
        }
        $text = (string) array_pop($chunks);
        foreach (array_reverse($chunks) as $chunk) {
            $text .= sprintf('%09d', $chunk);
        }
        return $text;
    }
}
