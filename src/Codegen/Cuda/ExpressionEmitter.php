<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Memory\FloatType;
use Photon\Compiler\IR;
use Photon\Compiler\Semantic\IntegerFunctions;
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
            $expr instanceof IR\Call => Symbols::function($expr->function) . '('
                . implode(', ', [...array_map($this->emit(...), $expr->arguments), 'status']) . ')',
            $expr instanceof IR\Index => $this->symbols->table($expr, $this->emit($expr->index)),
            // C evaluates only the selected operand, as PHP does.
            $expr instanceof IR\Truncation => $this->symbols->truncation() . '(' . $this->emit($expr->operand) . ')',
            $expr instanceof IR\Conditional => '(' . $this->emit($expr->condition) . ' ? ' . $this->emit($expr->then)
                . ' : ' . $this->emit($expr->else) . ')',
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
        $helper = match ($expr->operator) {
            IR\Arithmetic::ShiftLeft => 'shl',
            IR\Arithmetic::ShiftRight => 'shr',
            IR\Arithmetic::Modulo => 'mod',
            default => null,
        };
        if ($helper !== null) {
            return $this->symbols->integer($helper) . "($left, $right, status)";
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
        $arguments = array_map($this->emit(...), $expr->arguments);
        if (isset(IntegerFunctions::SIGNATURES[$expr->name])) {
            // photon\u32\add becomes photon_u32_add.
            $helper = str_replace('\\', '_', (string) preg_replace('/^photon\\\\/', '', $expr->name));
            if (in_array($helper, IntegerHelpers::STATUS, true)) {
                $arguments[] = 'status';
            }
            return $this->symbols->integer($helper) . '(' . implode(', ', $arguments) . ')';
        }
        $suffix = $this->symbols->type === FloatType::Float32 ? 'f' : '';
        $pi = $this->literal(M_PI);
        return match ($expr->name) {
            'abs' => "fabs$suffix({$arguments[0]})",
            'sqrt', 'exp', 'expm1', 'log', 'log10', 'log1p', 'pow', 'sin', 'cos', 'tan',
            'asin', 'acos', 'atan', 'atan2', 'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh',
            'floor', 'ceil', 'round', 'fmod', 'hypot'
                => $expr->name . $suffix . '(' . implode(', ', $arguments) . ')',
            // Overloaded for both precisions.
            'is_nan' => "isnan({$arguments[0]})",
            'is_finite' => "isfinite({$arguments[0]})",
            'is_infinite' => "isinf({$arguments[0]})",
            // IEEE division without the division-by-zero status of '/'.
            'fdiv' => "({$arguments[0]} / {$arguments[1]})",
            'pi' => $pi,
            // Same operations and order as PHP's implementation.
            'deg2rad' => "(({$arguments[0]} / {$this->literal(180.0)}) * $pi)",
            'rad2deg' => "(({$arguments[0]} / $pi) * {$this->literal(180.0)})",
            'min', 'max' => array_reduce(
                array_slice($arguments, 1),
                fn (string $result, string $next): string
                    => $this->symbols->extremum($expr->name, count($arguments)) . "($result, $next)",
                $arguments[0],
            ),
            default => throw new CompilationException(
                'PHT4001',
                $expr->position->file,
                $expr->position->line,
                'Unsupported CUDA math function',
            ),
        };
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
