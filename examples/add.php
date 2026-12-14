<?php

declare(strict_types=1);

use Photon\Attributes\Kernel;
use Photon\Backend\Cuda\CudaBackend;
use Photon\Runtime\Runtime;

require __DIR__ . '/../vendor/autoload.php';

#[Kernel]
function add(float $a, float $b): float
{
    return $a + $b;
}

$runtime = new Runtime(new CudaBackend());
$result = $runtime->map('add', $runtime->upload([1.5]), $runtime->upload([2.25]));
print_r($result->toArray());
