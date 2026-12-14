<?php

declare(strict_types=1);

namespace Photon\Memory;

use Photon\Exception\PhotonException;

final class Buffer
{
    private bool $released = false;

    /**
     * @internal
     * @param \Closure(): list<float> $download
     * @param \Closure(): void $free
     */
    public function __construct(
        private readonly int $length,
        private readonly \Closure $download,
        private readonly \Closure $free,
    ) {
        Float64::bytes($length);
    }

    private function __clone()
    {
    }

    public function count(): int
    {
        if ($this->released) {
            throw new PhotonException('Buffer already released');
        }
        return $this->length;
    }

    public function sizeInBytes(): int
    {
        return Float64::bytes($this->count());
    }

    /** @return list<float> */
    public function toArray(): array
    {
        $this->count();
        return ($this->download)();
    }

    public function release(): void
    {
        if (!$this->released) {
            ($this->free)();
            $this->released = true;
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
