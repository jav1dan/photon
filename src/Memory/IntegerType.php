<?php

declare(strict_types=1);

namespace Photon\Memory;

use Photon\Exception\BufferException;

/**
 * Integer element types. Kernels see every element as a PHP int. UInt64
 * stores the 64-bit two's complement pattern of the int, so values from
 * 2^63 upward appear as negative ints, as in pack('P') and unpack('P').
 */
enum IntegerType
{
    use BufferLayout;

    case Int32;
    case Int64;
    case UInt8;
    case UInt32;
    case UInt64;

    /** @return 1|4|8 */
    public function width(): int
    {
        return match ($this) {
            self::UInt8 => 1,
            self::Int32, self::UInt32 => 4,
            self::Int64, self::UInt64 => 8,
        };
    }

    private function format(): string
    {
        return match ($this) {
            self::UInt8 => 'C*',
            self::Int32, self::UInt32 => 'V*',
            self::Int64, self::UInt64 => 'P*',
        };
    }

    /** @return array{int, int}|null Inclusive range accepted by encode(), or null for any int. */
    private function range(): ?array
    {
        return match ($this) {
            self::UInt8 => [0, 0xFF],
            self::Int32 => [-0x80000000, 0x7FFFFFFF],
            self::UInt32 => [0, 0xFFFFFFFF],
            self::Int64, self::UInt64 => null,
        };
    }

    /** @param array<array-key, mixed> $values */
    public function encode(array $values): string
    {
        $this->bytes(count($values));
        if (!array_is_list($values)) {
            throw new BufferException("Expected a list of {$this->name} values");
        }
        $range = $this->range();
        foreach ($values as $value) {
            if (!is_int($value)) {
                throw new BufferException("Expected {$this->name} values");
            }
            if ($range !== null && ($value < $range[0] || $value > $range[1])) {
                throw new BufferException("Value outside {$this->name} range");
            }
        }
        return pack($this->format(), ...$values);
    }

    /** Keep the low bits of a PHP int, as stores to this type do. */
    public function wrap(int $value): int
    {
        return match ($this) {
            self::UInt8 => $value & 0xFF,
            self::UInt32 => $value & 0xFFFFFFFF,
            self::Int32 => (($value & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000,
            self::Int64, self::UInt64 => $value,
        };
    }

    /** @return list<int> */
    public function decode(string $bytes): array
    {
        $this->length($bytes);
        /** @var array<int, int> $values */
        $values = unpack($this->format(), $bytes);
        // V unpacks unsigned words. P already fills a signed 64-bit PHP integer.
        if ($this === self::Int32) {
            foreach ($values as $i => $value) {
                if ($value >= 0x80000000) {
                    $values[$i] = $value - 0x100000000;
                }
            }
        }
        return array_values($values);
    }
}
