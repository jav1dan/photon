<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

enum Logic: string
{
    case AndAlso = '&&';
    case OrElse = '||';
}
