<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Compiler\IR;
use Photon\Compiler\TypeSystem\ScalarType;

/** Per-kernel names and declarations, in first-use order. */
final class Symbols
{
    /** @var array<string, string> */
    private array $names = [];
    /** @var list<string> */
    private array $declarations = [];

    public function bind(IR\Parameter $parameter, int $index): void
    {
        $key = $parameter->type->name . ':' . $parameter->name;
        $name = 'v' . count($this->names);
        $this->names[$key] = $name;
        $this->declarations[] = "    double $name = input{$index}[i];";
    }

    public function variable(IR\Variable $variable): string
    {
        $key = $variable->type->name . ':' . $variable->name;
        if (!isset($this->names[$key])) {
            $type = match ($variable->type) {
                ScalarType::Float64 => 'double',
                ScalarType::Boolean => 'bool',
                ScalarType::Int64 => 'long long',
            };
            $name = 'v' . count($this->names);
            $this->names[$key] = $name;
            $this->declarations[] = "    $type $name;";
        }
        return $this->names[$key];
    }

    public function declarations(): string
    {
        return implode("\n", $this->declarations);
    }
}
