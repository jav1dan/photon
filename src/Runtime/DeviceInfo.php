<?php

declare(strict_types=1);

namespace Photon\Runtime;

final readonly class DeviceInfo
{
    public function __construct(
        public string $backend,
        public string $name,
        public int $ordinal = 0,
        public ?int $memoryBytes = null,
        public ?string $computeCapability = null,
        public ?int $driverVersion = null,
    ) {
    }
}
