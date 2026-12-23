<?php

declare(strict_types=1);

namespace Photon\Backend\Contracts;

use Photon\Memory\Buffer;
use Photon\Runtime\Reduction;

/** Scans, histograms, sorts and gathers over whole buffers. */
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

    /** The UInt32 input positions of the elements in the order of sort(). */
    public function argsort(Buffer $values): Buffer;

    /** Element k of the result is the element of $values at integer $indexes[k]. */
    public function gather(Buffer $values, Buffer $indexes): Buffer;
}
