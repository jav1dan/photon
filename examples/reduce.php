<?php

declare(strict_types=1);

use Photon\Backend\Cuda\CudaBackend;
use Photon\Runtime\Reduction;
use Photon\Runtime\Runtime;

require __DIR__ . '/../vendor/autoload.php';

$runtime = new Runtime(new CudaBackend());
$values = $runtime->upload([3.0, -2.0, 7.0, 4.0]);
foreach (Reduction::cases() as $operation) {
    $result = $runtime->reduce($operation, $values);
    printf("%s = %g\n", $operation->name, $result->toArray()[0]);
}
