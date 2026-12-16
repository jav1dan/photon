<?php

declare(strict_types=1);

namespace Photon\Runtime;

/** @internal Compiled kernels of a Runtime by function name. */
final class KernelRegistry
{
    /** @var array<string, CompiledKernel> */
    private array $kernels = [];

    /** @param \Closure(): CompiledKernel $compile */
    public function get(string $function, \Closure $compile): CompiledKernel
    {
        return $this->kernels[strtolower(ltrim($function, '\\'))] ??= $compile();
    }
}
