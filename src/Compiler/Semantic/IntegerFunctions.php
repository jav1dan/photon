<?php

declare(strict_types=1);

namespace Photon\Compiler\Semantic;

use Photon\Compiler\TypeSystem\ScalarType;

/**
 * Integer functions that kernels may call: intdiv and the intrinsics in
 * src/functions.php. The CPU backend runs the PHP functions themselves.
 */
final class IntegerFunctions
{
    private const I = ScalarType::Int64;
    private const B = ScalarType::Boolean;

    /** Case-folded name => [parameter types, return type]. */
    public const SIGNATURES = [
        'intdiv' => [[self::I, self::I], self::I],
        'photon\u8\add' => [[self::I, self::I], self::I],
        'photon\u8\sub' => [[self::I, self::I], self::I],
        'photon\u8\mul' => [[self::I, self::I], self::I],
        'photon\u8\rotl' => [[self::I, self::I], self::I],
        'photon\u8\rotr' => [[self::I, self::I], self::I],
        'photon\u32\add' => [[self::I, self::I], self::I],
        'photon\u32\sub' => [[self::I, self::I], self::I],
        'photon\u32\mul' => [[self::I, self::I], self::I],
        'photon\u32\mulhi' => [[self::I, self::I], self::I],
        'photon\u32\rotl' => [[self::I, self::I], self::I],
        'photon\u32\rotr' => [[self::I, self::I], self::I],
        'photon\u64\add' => [[self::I, self::I], self::I],
        'photon\u64\sub' => [[self::I, self::I], self::I],
        'photon\u64\mul' => [[self::I, self::I], self::I],
        'photon\u64\mulhi' => [[self::I, self::I], self::I],
        'photon\u64\shr' => [[self::I, self::I], self::I],
        'photon\u64\rotl' => [[self::I, self::I], self::I],
        'photon\u64\rotr' => [[self::I, self::I], self::I],
        'photon\u64\lt' => [[self::I, self::I], self::B],
        'photon\mod\add' => [[self::I, self::I, self::I], self::I],
        'photon\mod\sub' => [[self::I, self::I, self::I], self::I],
        'photon\mod\mul' => [[self::I, self::I, self::I], self::I],
        'photon\mod\pow' => [[self::I, self::I, self::I], self::I],
        'photon\ct\select' => [[self::B, self::I, self::I], self::I],
    ];
}
