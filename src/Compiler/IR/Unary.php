<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

enum Unary: string
{
    case Negate = '-';
    case Not = '!';
    case BitNot = '~';
}
