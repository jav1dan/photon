<?php

declare(strict_types=1);

namespace Photon\Runtime;

use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Exception\PhotonException;

final class CompiledKernel
{
    /**
     * @internal
     * @param \Closure(self): void $free
     * @param list<ScalarType> $parameters
     */
    public function __construct(
        public readonly int $arity,
        private ?\Closure $free,
        /** True when the kernel returns bool and can drive filter(). */
        public readonly bool $predicate = false,
        /** @internal Parameter kinds, which select the accepted buffer types. */
        public readonly array $parameters = [],
        /** @internal Result kind, which selects the output buffer type. */
        public readonly ScalarType $result = ScalarType::Float64,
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
