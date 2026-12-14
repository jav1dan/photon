<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;

final readonly class Constant extends Expression
{
    public function __construct(
        Position $position,
        public float|int|bool $value,
    ) {
        parent::__construct($position, match (true) {
            is_float($value) => ScalarType::Float64,
            is_int($value) => ScalarType::Int64,
            is_bool($value) => ScalarType::Boolean,
        });
    }
}
