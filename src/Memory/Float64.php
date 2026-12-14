<?php

declare(strict_types=1);

namespace Photon\Memory;

final class Float64
{
    /** @return int<0, max> */
    public static function bytes(int $length): int
    {
        return FloatType::Float64->bytes($length);
    }

    /** @param array<array-key, mixed> $values */
    public static function encode(array $values): string
    {
        return FloatType::Float64->encode($values);
    }

    public static function length(string $bytes): int
    {
        return FloatType::Float64->length($bytes);
    }

    /** @return list<float> */
    public static function decode(string $bytes): array
    {
        return FloatType::Float64->decode($bytes);
    }
}
