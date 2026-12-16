<?php

declare(strict_types=1);

namespace Photon\Runtime;

use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Exception\PhotonException;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;

final class CompiledKernel
{
    /**
     * @internal
     * @param \Closure(self): void $free
     * @param list<ScalarType> $parameters
     * @param list<FloatType|IntegerType|null> $tables
     * @param list<'row'|'column'|null> $indexes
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
        /** @internal Declared output type of maps, or null for the default. */
        public readonly FloatType|IntegerType|null $output = null,
        /** @internal Element types of #[Table] parameters, null for others. */
        public readonly array $tables = [],
        /** @internal 'row' or 'column' for #[Row] and #[Column] parameters, null for others. */
        public readonly array $indexes = [],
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
