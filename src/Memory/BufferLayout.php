<?php

declare(strict_types=1);

namespace Photon\Memory;

use Photon\Exception\BufferException;

/** @internal Shared byte counts for fixed-width element types. */
trait BufferLayout
{
    /** @return int<0, max> */
    public function bytes(int $length): int
    {
        if ($length < 0 || $length > intdiv(PHP_INT_MAX, $this->value)) {
            throw new BufferException("Invalid {$this->name} buffer length");
        }
        return $length * $this->value;
    }

    public function length(string $bytes): int
    {
        if (strlen($bytes) % $this->value !== 0) {
            throw new BufferException("Invalid {$this->name} byte count");
        }
        return intdiv(strlen($bytes), $this->value);
    }
}
