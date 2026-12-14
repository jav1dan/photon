<?php

declare(strict_types=1);

namespace Photon\Backend\Contracts;

use Photon\Memory\Buffer;
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\KernelDefinition;

/** Backends that evaluate a bool kernel during compaction, without a mask. */
interface FilterBackend extends CompactionBackend
{
    public function filter(CompiledKernel|KernelDefinition $predicate, Buffer $values, Buffer|float|int ...$arguments): Buffer;
}
