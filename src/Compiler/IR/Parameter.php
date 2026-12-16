<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Compiler\TypeSystem\ScalarType;

final readonly class Parameter
{
    /**
     * @param array{int, int}|null $range Declared inclusive range of an int parameter.
     * @param FloatType|IntegerType|null $table Element type of a #[Table] parameter, whose type is the element kind.
     * @param 'row'|'column'|null $index Set for #[Row] and #[Column] parameters, which take the row length as their argument.
     */
    public function __construct(
        public Position $position,
        public string $name,
        public ScalarType $type,
        public ?array $range = null,
        public FloatType|IntegerType|null $table = null,
        public ?string $index = null,
    ) {
    }
}
