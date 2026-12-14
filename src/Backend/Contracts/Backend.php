<?php

declare(strict_types=1);

namespace Photon\Backend\Contracts;

use Photon\Memory\Buffer;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\DeviceInfo;
use Photon\Runtime\KernelDefinition;

interface Backend
{
    public static function isAvailable(int $device = 0): bool;

    public function getDeviceInfo(): DeviceInfo;

    /**
     * Without a type, buffers have the backend's element type.
     *
     * @param list<float>|list<int> $values
     */
    public function upload(array $values, FloatType|IntegerType|null $type = null): Buffer;

    public function uploadBinary(string $bytes, FloatType|IntegerType|null $type = null): Buffer;

    /** Zero-filled. */
    public function allocate(int $length, FloatType|IntegerType|null $type = null): Buffer;

    public function compile(KernelDefinition $kernel): CompiledKernel;

    public function execute(CompiledKernel|KernelDefinition $kernel, Buffer|float|int ...$inputs): Buffer;

    public function synchronize(): void;
}
