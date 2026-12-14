<?php

declare(strict_types=1);

namespace Photon\Backend\Contracts;

use Photon\Memory\Buffer;
use Photon\Runtime\Reduction;

interface ReductionBackend
{
    public function reduce(Reduction $operation, Buffer $input): Buffer;
}
