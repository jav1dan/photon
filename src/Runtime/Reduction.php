<?php

declare(strict_types=1);

namespace Photon\Runtime;

/**
 * Float reductions take Sum, Min and Max. Integer reductions take all
 * cases: Sum wraps modulo 2^64, Min and Max order by the element type, so
 * UInt64 orders unsigned, and the bitwise cases combine all bits.
 */
enum Reduction
{
    case Sum;
    case Min;
    case Max;
    case BitAnd;
    case BitOr;
    case BitXor;
}
