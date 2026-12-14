<?php

declare(strict_types=1);

namespace Photon\Backend\Contracts;

use Photon\Compiler\IR\KernelFunction;
use Photon\Memory\Buffer;

interface Backend
{
    /** @param list<float> $values */
    public function upload(array $values): Buffer;

    public function execute(KernelFunction $kernel, Buffer $a, Buffer $b): Buffer;
}
