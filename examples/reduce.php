<?php

declare(strict_types=1);

use Photon\Attributes\Kernel;
use Photon\Backend\Cuda\CudaBackend;
use Photon\Runtime\Reduction;
use Photon\Runtime\Runtime;

require __DIR__ . '/../vendor/autoload.php';

#[Kernel]
function product(float $x, float $y): float
{
    return $x * $y;
}

$runtime = new Runtime(new CudaBackend());
$values = $runtime->upload([3.0, -2.0, 7.0, 4.0]);
foreach ([Reduction::Sum, Reduction::Min, Reduction::Max] as $operation) {
    $result = $runtime->reduce($operation, $values);
    printf("%s = %g\n", $operation->name, $result->toArray()[0]);
}

// Dot product without storing the element products.
$x = $runtime->upload([1.0, 2.0, 3.0]);
$y = $runtime->upload([4.0, -5.0, 6.0]);
$dot = $runtime->mapReduce(Reduction::Sum, 'product', $x, $y);
printf("Dot = %g\n", $dot->toArray()[0]);
