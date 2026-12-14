<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Memory\FloatType;
use Photon\Compiler\IR;
use Photon\Compiler\TypeSystem\ScalarType;

/** Per-kernel names and declarations, in first-use order. */
final class Symbols
{
    /** @var array<string, string> */
    private array $names = [];
    /** @var list<string> */
    private array $declarations = [];

    public readonly string $scalar;

    public function __construct(public readonly FloatType $type = FloatType::Float64)
    {
        $this->scalar = $type === FloatType::Float32 ? 'float' : 'double';
    }

    public function bind(IR\Parameter $parameter, int $index, bool $broadcast = false): void
    {
        $key = $parameter->type->name . ':' . $parameter->name;
        $name = 'v' . count($this->names);
        $this->names[$key] = $name;
        $value = "input{$index}[i]";
        if ($broadcast) {
            $value = $this->type === FloatType::Float32
                ? "__uint_as_float(static_cast<unsigned int>(input$index))"
                : "__longlong_as_double(input$index)";
        }
        $this->declarations[] = "    {$this->scalar} $name = $value;";
    }

    public function variable(IR\Variable $variable): string
    {
        $key = $variable->type->name . ':' . $variable->name;
        if (!isset($this->names[$key])) {
            $type = match ($variable->type) {
                ScalarType::Float64 => $this->scalar,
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
