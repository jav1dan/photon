<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;

/** A read of element $index of a #[Table] parameter. */
final readonly class Index extends Expression
{
    public function __construct(
        Position $position,
        ScalarType $type,
        public string $table,
        public Expression $index,
        public FloatType|IntegerType $element,
    ) {
        parent::__construct($position, $type);
    }
}
