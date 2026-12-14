<?php

declare(strict_types=1);

namespace Photon\Backend\Contracts;

use Photon\Memory\Buffer;
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\KernelDefinition;
use Photon\Runtime\Reduction;

/** Backends that reduce kernel results without storing them in a buffer. */
interface MapReductionBackend extends ReductionBackend
{
    public function mapReduce(
        Reduction $operation,
        CompiledKernel|KernelDefinition $kernel,
        Buffer|float|int ...$inputs,
    ): Buffer;
}
