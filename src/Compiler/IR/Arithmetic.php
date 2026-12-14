<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

enum Arithmetic: string
{
    case Add = '+';
    case Subtract = '-';
    case Multiply = '*';
    case Divide = '/';
    // Integer operations follow PHP: shifts by 64 or more give 0 or -1,
    // and negative shifts and zero divisors raise errors.
    case Modulo = '%';
    case BitAnd = '&';
    case BitOr = '|';
    case BitXor = '^';
    case ShiftLeft = '<<';
    case ShiftRight = '>>';

    public function isInteger(): bool
    {
        return !in_array($this, [self::Add, self::Subtract, self::Multiply, self::Divide], true);
    }
}
