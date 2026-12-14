<?php

declare(strict_types=1);

namespace Photon\Backend\Contracts;

use Photon\Memory\Buffer;
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\DeviceInfo;
use Photon\Runtime\KernelDefinition;

interface Backend
{
    public static function isAvailable(int $device = 0): bool;

    public function getDeviceInfo(): DeviceInfo;

    /** @param list<float>|list<int> $values */
    public function upload(array $values): Buffer;

    public function uploadBinary(string $bytes): Buffer;

    public function allocate(int $length): Buffer;

    public function compile(KernelDefinition $kernel): CompiledKernel;

    public function execute(CompiledKernel|KernelDefinition $kernel, Buffer|float|int ...$inputs): Buffer;

    public function synchronize(): void;
}
