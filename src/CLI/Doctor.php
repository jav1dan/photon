<?php

declare(strict_types=1);

namespace Photon\CLI;

use Photon\Attributes\Kernel;
use Photon\Backend\Cuda\CudaBackend;
use Photon\Backend\Cuda\NativeBridge;
use Photon\Exception\PhotonException;
use Photon\Runtime\Runtime;

#[Kernel]
function probe(float $x, float $y): float
{
    return $x + $y;
}

final class Doctor
{
    public function check(): string
    {
        $report = 'PHP ' . PHP_VERSION . ' (requires 8.4+)';
        try {
            $bridge = new NativeBridge();
            $report .= "\nFFI available, libphoton ABI " . NativeBridge::ABI . ' from ' . NativeBridge::library();
            $report .= "\nNVRTC " . $bridge->nvrtcVersion();
            $report .= "\n" . $this->devices($bridge);
            $runtime = new Runtime(new CudaBackend());
            $result = $runtime->map(__NAMESPACE__ . '\probe', $runtime->upload([1.25]), $runtime->upload([2.5]));
            if ($result->toArray() !== [3.75]) {
                throw new PhotonException('Unexpected CUDA result');
            }
            return $report . "\nCUDA kernel passed";
        } catch (PhotonException $error) {
            throw new PhotonException($report . "\nFailed: " . $error->getMessage(), 0, $error);
        }
    }

    public function devices(NativeBridge $bridge): string
    {
        $count = $bridge->deviceCount();
        if ($count === 0) {
            throw new PhotonException('No CUDA device found');
        }
        $lines = [];
        for ($i = 0; $i < $count; ++$i) {
            $device = $bridge->info($i);
            $lines[] = sprintf(
                '%d %s (compute %s, %d bytes, CUDA driver API %d)',
                $i,
                $device->name,
                $device->computeCapability,
                $device->memoryBytes,
                $device->driverVersion,
            );
        }
        return implode("\n", $lines);
    }
}
