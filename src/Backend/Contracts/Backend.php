<?php

declare(strict_types=1);

namespace Photon\Backend\Contracts;

use Photon\Compiler\IR\Float64Addition;
use Photon\Memory\Buffer;

interface Backend
{
    /** @param list<float> $values */
    public function upload(array $values): Buffer;

    public function execute(Float64Addition $kernel, Buffer $a, Buffer $b): Buffer;
}
