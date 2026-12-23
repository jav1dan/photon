<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

/** @internal Fixed CUDA programs that do not come from a PHP kernel. */
enum Builtin
{
    case Compaction;
    case Scan;
    case Histogram;
    case Sort;
    case ArgSort;
    case Gather;
    case Multiword;
    case Matmul;
    case Transpose;
}
