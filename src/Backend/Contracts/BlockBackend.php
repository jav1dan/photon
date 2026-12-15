<?php

declare(strict_types=1);

namespace Photon\Backend\Contracts;

use Photon\Memory\Buffer;
use Photon\Runtime\Reduction;

/** Scans, histograms and sorts over whole buffers. */
interface BlockBackend
{
    /**
     * Inclusive scan: element k combines elements 0 to k. Accepts the
     * buffers that reduce() accepts and returns the reduced element type.
     */
    public function scan(Reduction $operation, Buffer $input): Buffer;

    /** Count integer values in [0, $bins) into $bins Int64 counters. */
    public function histogram(Buffer $values, int $bins): Buffer;

    /** Sort ascending and keep equal elements in input order. */
    public function sort(Buffer $values): Buffer;
}
