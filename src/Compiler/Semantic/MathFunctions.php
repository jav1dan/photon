<?php

declare(strict_types=1);

namespace Photon\Compiler\Semantic;

/**
 * Internal PHP functions that kernels may call. The CPU backend runs the
 * PHP functions themselves, and CUDA code generation must match them.
 */
final class MathFunctions
{
    /** Name => [minimum arguments, maximum arguments or null without limit]. */
    public const ARITY = [
        'abs' => [1, 1], 'sqrt' => [1, 1], 'exp' => [1, 1], 'expm1' => [1, 1],
        'log' => [1, 1], 'log10' => [1, 1], 'log1p' => [1, 1], 'pow' => [2, 2],
        'sin' => [1, 1], 'cos' => [1, 1], 'tan' => [1, 1],
        'asin' => [1, 1], 'acos' => [1, 1], 'atan' => [1, 1], 'atan2' => [2, 2],
        'sinh' => [1, 1], 'cosh' => [1, 1], 'tanh' => [1, 1],
        'asinh' => [1, 1], 'acosh' => [1, 1], 'atanh' => [1, 1],
        'floor' => [1, 1], 'ceil' => [1, 1], 'round' => [1, 1],
        'fmod' => [2, 2], 'fdiv' => [2, 2], 'hypot' => [2, 2],
        'deg2rad' => [1, 1], 'rad2deg' => [1, 1], 'pi' => [0, 0],
        'min' => [2, null], 'max' => [2, null],
        'is_nan' => [1, 1], 'is_finite' => [1, 1], 'is_infinite' => [1, 1],
    ];

    /** Functions that return bool. */
    public const PREDICATES = ['is_nan', 'is_finite', 'is_infinite'];

    /** PHP returns an int when every operand is an int. */
    public const FLOAT_OPERAND = ['abs', 'pow'];

    /** PHP returns whichever operand wins, so every operand must be a float. */
    public const FLOAT_OPERANDS = ['min', 'max'];
}
