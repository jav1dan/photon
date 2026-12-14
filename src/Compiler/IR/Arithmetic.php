<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

enum Arithmetic: string
{
    case Add = '+';
    case Subtract = '-';
    case Multiply = '*';
    case Divide = '/';
}
