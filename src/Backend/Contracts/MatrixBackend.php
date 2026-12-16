<?php

declare(strict_types=1);

namespace Photon\Backend\Contracts;

use Photon\Memory\Buffer;

/** Products and transposes of dense row-major matrices stored in buffers. */
interface MatrixBackend
{
    /**
     * C = A B for A of $m x $k and B of $k x $n, both float buffers of one
     * type. Every element of C adds its $k products in order, starting from
     * zero, with separately rounded multiplication and addition.
     */
    public function matmul(Buffer $a, Buffer $b, int $m, int $n, int $k): Buffer;

    /** The $columns x $rows transpose of a $rows x $columns matrix. */
    public function transpose(Buffer $matrix, int $rows, int $columns): Buffer;
}
