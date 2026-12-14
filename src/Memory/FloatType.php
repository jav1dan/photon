<?php

declare(strict_types=1);

namespace Photon\Memory;

use Photon\Exception\BufferException;

enum FloatType: int
{
    case Float32 = 4;
    case Float64 = 8;

    private function format(): string
    {
        return $this === self::Float32 ? 'g*' : 'e*';
    }

    /** @return int<0, max> */
    public function bytes(int $length): int
    {
        if ($length < 0 || $length > intdiv(PHP_INT_MAX, $this->value)) {
            throw new BufferException("Invalid {$this->name} buffer length");
        }
        return $length * $this->value;
    }

    /** @param array<array-key, mixed> $values */
    public function encode(array $values): string
    {
        $this->bytes(count($values));
        if (!array_is_list($values)) {
            throw new BufferException("Expected a list of {$this->name} values");
        }
        foreach ($values as $value) {
            if (!is_float($value)) {
                throw new BufferException("Expected {$this->name} values");
            }
        }
        return pack($this->format(), ...$values);
    }

    public function length(string $bytes): int
    {
        if (strlen($bytes) % $this->value !== 0) {
            throw new BufferException("Invalid {$this->name} byte count");
        }
        return intdiv(strlen($bytes), $this->value);
    }

    /** @return list<float> */
    public function decode(string $bytes): array
    {
        $this->length($bytes);
        /** @var array<int, float> $values */
        $values = unpack($this->format(), $bytes);
        return array_values($values);
    }
}
