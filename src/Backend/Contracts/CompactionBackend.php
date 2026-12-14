<?php

declare(strict_types=1);

namespace Photon\Backend\Contracts;

use Photon\Memory\Buffer;

interface CompactionBackend
{
    /** Keep values whose mask element is nonzero or NaN, in input order. */
    public function compact(Buffer $values, Buffer $mask): Buffer;
}
