<?php

declare(strict_types=1);

use Photon\Attributes\Kernel;
use Photon\Backend\Cuda\CudaBackend;
use Photon\Runtime\Runtime;

require __DIR__ . '/../vendor/autoload.php';

#[Kernel]
function between(float $x, float $low, float $high): bool
{
    return $x >= $low && $x <= $high;
}

$runtime = new Runtime(new CudaBackend());
$values = $runtime->upload([3.0, -2.0, 7.0, 4.0, 0.5]);
print_r($runtime->filter('between', $values, 0.0, 5.0)->toArray());

$mask = $runtime->map('between', $values, 0.0, 5.0);
print_r($mask->toArray());
print_r($runtime->compact($values, $mask)->toArray());
