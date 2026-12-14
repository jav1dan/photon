<?php

declare(strict_types=1);

namespace Photon\Memory;

use Photon\Exception\BufferException;
use Photon\Exception\PhotonException;

final class Buffer
{
    /**
     * @internal
     * @param \Closure(self): string $download
     * @param \Closure(self): void $free
     */
    public function __construct(
        private readonly int $length,
        private ?\Closure $download,
        private ?\Closure $free,
        public readonly FloatType|IntegerType $type = FloatType::Float64,
    ) {
        $this->type->bytes($length);
    }

    private function __clone()
    {
    }

    public function count(): int
    {
        if ($this->download === null) {
            throw new BufferException('Buffer already released');
        }
        return $this->length;
    }

    public function sizeInBytes(): int
    {
        return $this->type->bytes($this->count());
    }

    public function toBinary(): string
    {
        if ($this->download === null) {
            throw new BufferException('Buffer already released');
        }
        return ($this->download)($this);
    }

    /** @return list<float|int> */
    public function toArray(): array
    {
        return $this->type->decode($this->toBinary());
    }

    public function release(): void
    {
        if ($this->free !== null) {
            ($this->free)($this);
            $this->free = null;
            $this->download = null;
        }
    }

    public function __destruct()
    {
        try {
            $this->release();
        } catch (PhotonException $error) {
            error_log($error->getMessage());
        }
    }
}
