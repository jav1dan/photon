<?php

declare(strict_types=1);

namespace Photon\Memory;

use Photon\Exception\BufferException;

enum IntegerType: int
{
    use BufferLayout;

    case Int32 = 4;
    case Int64 = 8;

    private function format(): string
    {
        return $this === self::Int32 ? 'V*' : 'P*';
    }

    /** @param array<array-key, mixed> $values */
    public function encode(array $values): string
    {
        $this->bytes(count($values));
        if (!array_is_list($values)) {
            throw new BufferException("Expected a list of {$this->name} values");
        }
        foreach ($values as $value) {
            if (!is_int($value)) {
                throw new BufferException("Expected {$this->name} values");
            }
            if ($this === self::Int32 && ($value < -2147483648 || $value > 2147483647)) {
                throw new BufferException('Value outside Int32 range');
            }
        }
        return pack($this->format(), ...$values);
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
