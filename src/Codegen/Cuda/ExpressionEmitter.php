<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Memory\FloatType;
use Photon\Compiler\IR;
use Photon\Exception\CompilationException;

final readonly class ExpressionEmitter
{
    public function __construct(private Symbols $symbols)
    {
    }

    public function emit(IR\Expression $expr): string
    {
        return match (true) {
            $expr instanceof IR\Variable => $this->symbols->variable($expr),
            $expr instanceof IR\Constant => $this->literal($expr->value),
            $expr instanceof IR\TypeConversion => "static_cast<{$this->symbols->scalar}>(" . $this->emit($expr->operand) . ')',
            $expr instanceof IR\UnaryOperation => '(' . $expr->operator->value . $this->emit($expr->operand) . ')',
            $expr instanceof IR\LogicalOperation, $expr instanceof IR\Comparison, $expr instanceof IR\BinaryOperation
                => $this->binary($expr),
            $expr instanceof IR\FunctionCall => $this->call($expr),
            default => throw new \LogicException('Unknown expression ' . $expr::class),
        };
    }

    private function binary(IR\LogicalOperation|IR\Comparison|IR\BinaryOperation $expr): string
    {
        $left = $this->emit($expr->left);
        $right = $this->emit($expr->right);
        if ($expr->operator === IR\Arithmetic::Divide) {
            return "photon_div($left, $right, status)";
        }
        // The frontend requires identical operand types for comparisons.
        $operator = match ($expr->operator) {
            IR\Relation::Identical => '==',
            IR\Relation::NotIdentical => '!=',
            default => $expr->operator->value,
        };
        return "($left $operator $right)";
    }

    private function call(IR\FunctionCall $expr): string
    {
        $name = match ($expr->name) {
            'abs' => 'fabs',
            'sqrt', 'sin', 'cos', 'tan', 'exp', 'log', 'log10', 'pow', 'floor', 'ceil' => $expr->name,
            default => throw new CompilationException(
                'PHT4001',
                $expr->position->file,
                $expr->position->line,
                'Unsupported CUDA math function',
            ),
        };
        if ($this->symbols->type === FloatType::Float32) {
            $name .= 'f';
        }
        return $name . '(' . implode(', ', array_map($this->emit(...), $expr->arguments)) . ')';
    }

    private function literal(float|int|bool $value): string
    {
        if (is_bool($value)) {
            return $value ? 'true' : 'false';
        }
        if (is_int($value)) {
            return $value . 'LL';
        }
        // Exact IEEE 754 bits, independent of locale and PHP precision settings.
        if ($this->symbols->type === FloatType::Float32) {
            return '__uint_as_float(0x' . bin2hex(pack('G', $value)) . 'U)';
        }
        return '__longlong_as_double(0x' . bin2hex(pack('E', $value)) . 'ULL)';
    }
}
