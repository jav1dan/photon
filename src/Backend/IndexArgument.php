<?php

declare(strict_types=1);

namespace Photon\Backend;

/**
 * @internal The argument of a #[Row] or #[Column] parameter: the row length
 * of the elements, from which each index derives its row or column.
 */
final readonly class IndexArgument
{
    public function __construct(public int $columns, public bool $row)
    {
    }

    public function at(int $index): int
    {
        return $this->row ? intdiv($index, $this->columns) : $index % $this->columns;
    }
}
