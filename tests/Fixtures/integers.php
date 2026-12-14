<?php

declare(strict_types=1);

namespace Bits;

use Photon\Attributes\Kernel;
use Photon\ct;
use Photon\mod;
use Photon\u32;
use Photon\u64;
use Photon\u8;

#[Kernel]
function mix(int $a, int $b): int
{
    $x = ($a & $b) | (~$a ^ $b);
    $x ^= $a << 3;
    $x |= $b >> 61;
    return $x % 1000003;
}

#[Kernel]
function shift(int $a, int $n): int
{
    return ($a << $n) ^ ($a >> $n);
}

#[Kernel]
function remainder(int $a, int $b): int
{
    return $a % $b;
}

#[Kernel]
function quotient(int $a, int $b): int
{
    return intdiv($a, $b);
}

#[Kernel]
function wrapping(int $a, int $b): int
{
    return u64\add($a, $b) ^ u64\sub($a, $b) ^ u64\mul($a, $b) ^ u64\mulhi($a, $b)
        ^ u64\rotl($a, $b) ^ u64\rotr($b, $a) ^ u64\shr($a, $b & 63);
}

#[Kernel]
function words(int $a, int $b): int
{
    return u32\add($a, $b) ^ u32\sub($a, $b) ^ (u32\mul($a, $b) << 1) ^ (u32\mulhi($a, $b) << 2)
        ^ (u32\rotl($a, $b) << 3) ^ (u32\rotr($a, $b) << 4);
}

#[Kernel]
function bytes(int $a, int $b): int
{
    return u8\add($a, $b) | (u8\sub($a, $b) << 8) | (u8\mul($a, $b) << 16)
        | (u8\rotl($a, $b) << 24) | (u8\rotr($a, $b) << 32);
}

#[Kernel]
function modular(int $a, int $b, int $m): int
{
    return mod\add($a, $b, $m) ^ mod\sub($a, $b, $m) ^ mod\mul($a, $b, $m);
}

#[Kernel]
function power(int $base, int $exponent, int $m): int
{
    return mod\pow($base, $exponent, $m);
}

#[Kernel]
function unsigned(int $a, int $b): bool
{
    return u64\lt($a, $b);
}

#[Kernel]
function pick(int $a, int $b): int
{
    return ct\select($a > $b, $a, $b);
}

#[Kernel]
function counter(int $seed): int
{
    // A splitmix64 step, a common GPU random number generator.
    $z = u64\add($seed, -7046029254386353131);
    $z = u64\mul($z ^ u64\shr($z, 30), -4658895280553007687);
    $z = u64\mul($z ^ u64\shr($z, 27), -7723592293110705685);
    for ($i = 0; $i < 4; ++$i) {
        $z = u64\rotl($z, $i) ^ $i;
    }
    return $z ^ u64\shr($z, 31);
}

#[Kernel]
function identity(int $a): int
{
    return $a;
}

#[Kernel]
function float(float $a): float
{
    return $a;
}
