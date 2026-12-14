<?php

declare(strict_types=1);

use Photon\Attributes\Kernel;
use Photon\Backend\Cuda\CudaBackend;
use Photon\Runtime\Runtime;

require __DIR__ . '/../vendor/autoload.php';

#[Kernel]
function calculate(float $x, float $y): float
{
    return sqrt($x * $x + $y * $y);
}

$runtime = new Runtime(new CudaBackend());
$x = $runtime->upload([3.0, 5.0, 8.0]);
$y = $runtime->upload([4.0, 12.0, 15.0]);
print_r($runtime->map('calculate', $x, $y)->toArray());
