<?php

declare(strict_types=1);

namespace Photon\Backend\Contracts;

use Photon\Memory\Buffer;

/** @internal Fixed-width integer arithmetic for Photon\Runtime\BigIntegers. */
interface MultiwordBackend
{
    /**
     * Apply an operation of Photon\Codegen\Cuda\MultiwordGenerator::OPERATIONS
     * to $count integers of $limbs UInt64 limbs. Each operand holds $count
     * integers or one, which every index reads. Modular operations take the
     * Montgomery context of BigIntegers::modulus() last.
     */
    public function multiword(string $operation, int $limbs, int $count, Buffer ...$operands): Buffer;
}
