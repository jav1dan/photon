<?php

declare(strict_types=1);

namespace Photon\Compiler\TypeSystem;

enum ScalarType
{
    case Float64;
    case Int64;
    case Boolean;
}
