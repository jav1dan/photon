<?php

declare(strict_types=1);

namespace Photon\Compiler\Semantic;

/**
 * How this process evaluates min() and max() of two floats. PHP compiles
 * such calls to frameless calls, which compare a with b, while the regular
 * functions compare b with a. The results differ for NaN and signed zeros.
 * Xdebug disables frameless calls, so the PHP version does not tell which
 * one runs.
 *
 * @internal
 */
final class PairExtrema
{
    private static ?bool $frameless = null;

    public static function frameless(): bool
    {
        return self::$frameless ??= is_nan(self::larger(-2.5, NAN));
    }

    /** Parameters keep the compiler from folding the call. */
    private static function larger(float $a, float $b): float
    {
        return \max($a, $b);
    }
}
