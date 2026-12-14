<?php

declare(strict_types=1);

use Photon\Attributes\Kernel;
use Photon\Backend\Cuda\CudaBackend;
use Photon\Runtime\Runtime;

require __DIR__ . '/../vendor/autoload.php';

#[Kernel]
function scale(float $x, float $factor): float
{
    return $x * $factor;
}

$runtime = new Runtime(new CudaBackend());
$x = $runtime->upload([1.0, 2.0, 3.0]);
print_r($runtime->map('scale', $x, 2.5)->toArray());
