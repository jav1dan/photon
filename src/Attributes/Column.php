<?php

declare(strict_types=1);

namespace Photon\Attributes;

/**
 * Marks an int parameter that receives the column of the element a kernel
 * computes, instead of an argument. Runtime::mapMatrix() numbers rows and
 * columns from 0; map(), filter() and mapReduce() treat their buffers as
 * one row, so the row is 0 and the column is the element index. The
 * parameter is public in constant-time kernels and lies in [0, 2^32 - 1].
 */
#[\Attribute(\Attribute::TARGET_PARAMETER)]
final class Column
{
}
