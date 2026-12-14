<?php

declare(strict_types=1);

namespace Photon\Runtime;

use Photon\Exception\PhotonException;

final class CompiledKernel
{
    /**
     * @internal
     * @param \Closure(self): void $free
     */
    public function __construct(
        public readonly int $arity,
        private ?\Closure $free,
        /** True when the kernel returns bool and can drive filter(). */
        public readonly bool $predicate = false,
    ) {
    }

    private function __clone()
    {
    }

    public function release(): void
    {
        if ($this->free !== null) {
            ($this->free)($this);
            $this->free = null;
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
