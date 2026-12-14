<?php

declare(strict_types=1);

namespace Secret;

use Photon\Attributes\ConstantTime;
use Photon\Attributes\Kernel;
use Photon\Attributes\NotSecret;
use Photon\ct;
use Photon\mod;
use Photon\u32;
use Photon\u64;

/** One ChaCha20 double round on a column of four 32-bit words, packed into two UInt64 values. */
#[Kernel]
#[ConstantTime]
function chacha(int $ab, int $cd): int
{
    $a = $ab & 0xFFFFFFFF;
    $b = u64\shr($ab, 32);
    $c = $cd & 0xFFFFFFFF;
    $d = u64\shr($cd, 32);
    for ($round = 0; $round < 10; ++$round) {
        $a = u32\add($a, $b);
        $d = u32\rotl($d ^ $a, 16);
        $c = u32\add($c, $d);
        $b = u32\rotl($b ^ $c, 12);
        $a = u32\add($a, $b);
        $d = u32\rotl($d ^ $a, 8);
        $c = u32\add($c, $d);
        $b = u32\rotl($b ^ $c, 7);
    }
    return ($a ^ $b ^ $c) | ($d << 32);
}

#[Kernel, ConstantTime]
function exponent(int $base, int $secret, #[NotSecret] int $modulus): int
{
    return mod\pow($base, $secret, $modulus);
}

#[Kernel]
#[ConstantTime]
function choose(int $key, int $guess): int
{
    $equal = ($key ^ $guess) === 0;
    $mask = ct\select($equal, -1, 0);
    $total = 0;
    for ($i = 0; $i < 64; ++$i) {
        $total = u64\add($total, u64\rotl($mask & $key, $i));
    }
    return ct\select($key < $guess, $total, ~$total);
}

#[Kernel]
function leaky(int $key, int $guess): int
{
    $result = 0;
    if ($key === $guess) {
        $result = 1;
    }
    return $result;
}

#[Kernel]
function branchy(int $key, int $guess): int
{
    $result = $guess;
    if ($key === $guess) {
        for ($i = 0; $i < 1000; ++$i) {
            $result = u64\mul(u64\rotl($result, 7), $key | 1);
        }
    }
    return $result;
}

#[Kernel, ConstantTime]
function positive(float $x): bool
{
    return $x > 0.0;
}
