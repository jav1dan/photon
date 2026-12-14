<?php

declare(strict_types=1);

namespace Photon\Memory;

use Photon\Exception\BufferException;

final class Float64
{
    /** @return int<0, max> */
    public static function bytes(int $length): int
    {
        if ($length < 0 || $length > intdiv(PHP_INT_MAX, 8)) {
            throw new BufferException('Invalid Float64 buffer length');
        }
        return $length * 8;
    }

    /** @param array<array-key, mixed> $values */
    public static function encode(array $values): string
    {
        self::bytes(count($values));
        if (!array_is_list($values)) {
            throw new BufferException('Expected a list of Float64 values');
        }
        foreach ($values as $value) {
            if (!is_float($value)) {
                throw new BufferException('Expected Float64 values');
            }
        }
        return pack('e*', ...$values);
    }

    public static function length(string $bytes): int
    {
        if (strlen($bytes) % 8 !== 0) {
            throw new BufferException('Invalid Float64 byte count');
        }
        return intdiv(strlen($bytes), 8);
    }

    /** @return list<float> */
    public static function decode(string $bytes): array
    {
        self::length($bytes);
        /** @var array<int, float> $values */
        $values = unpack('e*', $bytes);
        return array_values($values);
    }
}
