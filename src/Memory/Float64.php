<?php

declare(strict_types=1);

namespace Photon\Memory;

use Photon\Exception\PhotonException;

final class Float64
{
    /** @return int<0, max> */
    public static function bytes(int $length): int
    {
        if ($length < 0 || $length > intdiv(PHP_INT_MAX, 8)) {
            throw new PhotonException('Invalid Float64 buffer length');
        }
        return $length * 8;
    }

    /** @param array<array-key, mixed> $values */
    public static function encode(array $values): string
    {
        self::bytes(count($values));
        if (!array_is_list($values)) {
            throw new PhotonException('Expected a list of Float64 values');
        }
        foreach ($values as $value) {
            if (!is_float($value)) {
                throw new PhotonException('Expected Float64 values');
            }
        }
        return pack('e*', ...$values);
    }

    /** @return list<float> */
    public static function decode(string $bytes): array
    {
        if (strlen($bytes) % 8 !== 0) {
            throw new PhotonException('Invalid Float64 byte count');
        }
        /** @var array<int, float> $values */
        $values = unpack('e*', $bytes);
        return array_values($values);
    }
}
