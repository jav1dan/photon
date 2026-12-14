<?php

declare(strict_types=1);

use Photon\Attributes\Kernel;
use Photon\Backend\Cpu\CpuBackend;
use Photon\Runtime\Runtime;

require __DIR__ . '/../vendor/autoload.php';

#[Kernel]
function distance(float $x, float $y): float
{
    return sqrt($x * $x + $y * $y);
}

$runtime = new Runtime(new CpuBackend());
$kernel = $runtime->compile('distance');
$x = $runtime->uploadBinary(pack('e*', 3.0, 5.0, 8.0));
$y = $runtime->upload([4.0, 12.0, 15.0]);
$result = $runtime->map($kernel, $x, $y);
print_r($result->toArray());
print_r($runtime->map($kernel, $result, $runtime->allocate(3))->toArray());
$kernel->release();
