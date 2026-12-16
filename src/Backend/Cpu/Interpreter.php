<?php

declare(strict_types=1);

namespace Photon\Backend\Cpu;

use Photon\Compiler\IR;
use Photon\Compiler\Semantic\IntegerFunctions;
use Photon\Compiler\TypeSystem\ScalarType;

/**
 * Runs kernel IR in PHP with every float value rounded to Float32, as CUDA
 * Float32 kernels compute without fused multiply-add. Addition,
 * subtraction, multiplication, division and sqrt are correctly rounded in
 * both, because a double holds more than twice the float precision, so
 * rounding the double result again gives the float result. Conversions,
 * comparisons, abs, floor, ceil, round, fmod, fdiv, min and max are exact
 * too. Other math functions round PHP's double result, while CUDA's float
 * versions may differ by a few units in the last place.
 *
 * Integer operations, intrinsics and errors are PHP's own.
 *
 * @internal
 */
final class Interpreter
{
    /** @var array<string, list<float|int>> Tables of the current call, by parameter name. */
    private array $tables = [];

    /** @param int $php PHP_VERSION_ID whose min and max semantics CUDA follows. */
    public function __construct(private readonly IR\KernelFunction $kernel, private readonly int $php = PHP_VERSION_ID)
    {
    }

    public static function single(float $value): float
    {
        /** @var array{1: float} $bits */
        $bits = unpack('g', pack('g', $value));
        return $bits[1];
    }

    /** Round an int to the nearest Float32, ties to even, without double rounding. */
    public static function fromInt(int $value): float
    {
        if ($value >= -(1 << 53) && $value <= 1 << 53) {
            return self::single((float) $value);
        }
        if ($value === PHP_INT_MIN) {
            return -9.223372036854775808E18;
        }
        $magnitude = abs($value);
        $shift = 0;
        while ($magnitude >> $shift >= 1 << 24) {
            ++$shift;
        }
        $quotient = $magnitude >> $shift;
        $rest = $magnitude & ((1 << $shift) - 1);
        $half = 1 << ($shift - 1);
        if ($rest > $half || ($rest === $half && ($quotient & 1) === 1)) {
            ++$quotient;
        }
        $result = $quotient * 2.0 ** $shift;
        return $value < 0 ? -$result : $result;
    }

    /** `(int)` of a float as PHP converts it, without PHP 8.5's warning for floats outside the int range. */
    public static function truncate(float $value): int
    {
        if (!is_finite($value)) {
            return 0;
        }
        if ($value >= -9223372036854775808.0 && $value < 9223372036854775808.0) {
            return (int) $value;
        }
        // Such floats are multiples of 2048, so fmod and the subtraction are exact.
        $m = fmod($value, 18446744073709551616.0);
        if ($m < 0.0) {
            $m += 18446744073709551616.0;
        }
        return $m >= 9223372036854775808.0 ? (int) ($m - 18446744073709551616.0) : (int) $m;
    }

    /** @param float|int|list<float|int> ...$arguments Tables arrive as lists. */
    public function __invoke(float|int|array ...$arguments): float|int|bool
    {
        $scope = [];
        $this->tables = [];
        foreach ($this->kernel->parameters as $index => $parameter) {
            $value = $arguments[$index] ?? throw new \LogicException('Missing kernel argument');
            if (is_array($value)) {
                $this->tables[$parameter->name] = $parameter->table instanceof \Photon\Memory\FloatType
                    ? array_map(static fn ($element): float => self::single((float) $element), $value)
                    : $value;
                continue;
            }
            // Float64 buffers and float scalars round to the kernel precision.
            $scope[$parameter->type->name . ':' . $parameter->name] = $parameter->type === ScalarType::Int64
                ? (int) $value
                : self::single((float) $value);
        }
        return $this->block($this->kernel->body, $scope) ?? throw new \LogicException('Missing return');
    }

    /** @param list<IR\Statement> $statements
     *  @param array<string, float|int|bool> $scope */
    private function block(array $statements, array &$scope): float|int|bool|null
    {
        foreach ($statements as $statement) {
            if ($statement instanceof IR\Assignment) {
                $scope[self::key($statement->target)] = $this->value($statement->value, $scope);
            } elseif ($statement instanceof IR\ReturnStatement) {
                return $this->value($statement->value, $scope);
            } elseif ($statement instanceof IR\IfStatement) {
                $result = $this->block($this->value($statement->condition, $scope) === true ? $statement->then : $statement->else, $scope);
                if ($result !== null) {
                    return $result;
                }
            } elseif ($statement instanceof IR\ForLoop) {
                $counter = self::key($statement->counter);
                $scope[$counter] = $statement->first;
                for ($k = 0; $k < $statement->iterations; ++$k) {
                    $result = $this->block($statement->body, $scope);
                    if ($result !== null) {
                        return $result;
                    }
                    $scope[$counter] = (int) $scope[$counter] + $statement->step;
                }
            } else {
                throw new \LogicException('Unknown statement ' . $statement::class);
            }
        }
        return null;
    }

    /** @param array<string, float|int|bool> $scope */
    private function invoke(IR\Call $call, array $scope): float|int|bool
    {
        $function = $this->kernel->helpers[$call->function] ?? throw new \LogicException("Unknown function $call->function");
        $local = [];
        foreach ($function->parameters as $index => $parameter) {
            $local[$parameter->type->name . ':' . $parameter->name] = $this->value($call->arguments[$index], $scope);
        }
        return $this->block($function->body, $local) ?? throw new \LogicException('Missing return');
    }

    private static function key(IR\Variable $variable): string
    {
        return $variable->type->name . ':' . $variable->name;
    }

    /** @param array<string, float|int|bool> $scope */
    private function value(IR\Expression $expr, array $scope): float|int|bool
    {
        return match (true) {
            $expr instanceof IR\Variable => $scope[self::key($expr)] ?? throw new \LogicException("Undefined $expr->name"),
            $expr instanceof IR\Constant => is_float($expr->value) ? self::single($expr->value) : $expr->value,
            $expr instanceof IR\TypeConversion => self::fromInt((int) $this->value($expr->operand, $scope)),
            $expr instanceof IR\UnaryOperation => $this->unary($expr, $this->value($expr->operand, $scope)),
            $expr instanceof IR\LogicalOperation => $expr->operator === IR\Logic::AndAlso
                ? $this->value($expr->left, $scope) === true && $this->value($expr->right, $scope) === true
                : $this->value($expr->left, $scope) === true || $this->value($expr->right, $scope) === true,
            $expr instanceof IR\Comparison => self::compare($expr->operator, $this->value($expr->left, $scope), $this->value($expr->right, $scope)),
            $expr instanceof IR\BinaryOperation => $this->binary($expr, $this->value($expr->left, $scope), $this->value($expr->right, $scope)),
            $expr instanceof IR\Truncation => self::truncate((float) $this->value($expr->operand, $scope)),
            $expr instanceof IR\Call => $this->invoke($expr, $scope),
            $expr instanceof IR\Conditional => $this->value($this->value($expr->condition, $scope) === true ? $expr->then : $expr->else, $scope),
            $expr instanceof IR\Index => $this->index($expr, (int) $this->value($expr->index, $scope)),
            $expr instanceof IR\FunctionCall => $this->call($expr, array_map(fn ($argument) => $this->value($argument, $scope), $expr->arguments)),
            default => throw new \LogicException('Unknown expression ' . $expr::class),
        };
    }

    private function index(IR\Index $expr, int $index): float|int
    {
        return $this->tables[$expr->table][$index]
            ?? throw new \Photon\Exception\KernelExecutionException("Table index outside the table: Undefined array key $index");
    }

    private function unary(IR\UnaryOperation $expr, float|int|bool $operand): float|int|bool
    {
        return match ($expr->operator) {
            IR\Unary::Not => !$operand,
            IR\Unary::BitNot => ~(int) $operand,
            IR\Unary::Negate => is_float($operand) ? -$operand : -(int) $operand,
        };
    }

    private static function compare(IR\Relation $relation, float|int|bool $left, float|int|bool $right): bool
    {
        return match ($relation) {
            // Operands have one type, where == and === agree.
            IR\Relation::Equal, IR\Relation::Identical => $left == $right,
            IR\Relation::NotEqual, IR\Relation::NotIdentical => $left != $right,
            IR\Relation::Less => $left < $right,
            IR\Relation::Greater => $left > $right,
            IR\Relation::LessOrEqual => $left <= $right,
            IR\Relation::GreaterOrEqual => $left >= $right,
        };
    }

    private function binary(IR\BinaryOperation $expr, float|int|bool $left, float|int|bool $right): float|int
    {
        if ($expr->type === ScalarType::Int64) {
            $a = (int) $left;
            $b = (int) $right;
            return match ($expr->operator) {
                IR\Arithmetic::Add => $a + $b,
                IR\Arithmetic::Subtract => $a - $b,
                IR\Arithmetic::Multiply => $a * $b,
                IR\Arithmetic::Modulo => $a % $b,
                IR\Arithmetic::BitAnd => $a & $b,
                IR\Arithmetic::BitOr => $a | $b,
                IR\Arithmetic::BitXor => $a ^ $b,
                IR\Arithmetic::ShiftLeft => $a << $b,
                IR\Arithmetic::ShiftRight => $a >> $b,
                IR\Arithmetic::Divide => throw new \LogicException('Integer division reached the interpreter'),
            };
        }
        $a = (float) $left;
        $b = (float) $right;
        return self::single(match ($expr->operator) {
            IR\Arithmetic::Add => $a + $b,
            IR\Arithmetic::Subtract => $a - $b,
            IR\Arithmetic::Multiply => $a * $b,
            IR\Arithmetic::Divide => $a / $b,
            default => throw new \LogicException('Integer operator on floats'),
        });
    }

    /** @param list<float|int|bool> $arguments */
    private function call(IR\FunctionCall $expr, array $arguments): float|int|bool
    {
        $name = $expr->name;
        if (isset(IntegerFunctions::SIGNATURES[$name])) {
            /** @var callable(int...): (int|bool) $function */
            $function = $name;
            return $function(...array_map(intval(...), $arguments));
        }
        $x = (float) ($arguments[0] ?? 0.0);
        $y = (float) ($arguments[1] ?? 0.0);
        $pi = self::single(M_PI);
        return match ($name) {
            'is_nan' => is_nan($x),
            'is_finite' => is_finite($x),
            'is_infinite' => is_infinite($x),
            'pi' => $pi,
            'fdiv' => self::single(fdiv($x, $y)),
            'deg2rad' => self::single(self::single($x / 180.0) * $pi),
            'rad2deg' => self::single(self::single($x / $pi) * 180.0),
            'min', 'max' => $this->extremum($name, array_map(floatval(...), $arguments)),
            'abs', 'sqrt', 'exp', 'expm1', 'log', 'log10', 'log1p', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan',
            'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh', 'floor', 'ceil', 'round' => self::single(self::unaryMath($name, $x)),
            'pow' => self::single($x ** $y),
            'atan2' => self::single(atan2($x, $y)),
            'fmod' => self::single(fmod($x, $y)),
            'hypot' => self::single(hypot($x, $y)),
            default => throw new \LogicException("Unsupported function $name"),
        };
    }

    private static function unaryMath(string $name, float $x): float
    {
        return match ($name) {
            'abs' => abs($x),
            'sqrt' => sqrt($x),
            'exp' => exp($x),
            'expm1' => expm1($x),
            'log' => log($x),
            'log10' => log10($x),
            'log1p' => log1p($x),
            'sin' => sin($x),
            'cos' => cos($x),
            'tan' => tan($x),
            'asin' => asin($x),
            'acos' => acos($x),
            'atan' => atan($x),
            'sinh' => sinh($x),
            'cosh' => cosh($x),
            'tanh' => tanh($x),
            'asinh' => asinh($x),
            'acosh' => acosh($x),
            'atanh' => atanh($x),
            'floor' => floor($x),
            'ceil' => ceil($x),
            default => round($x),
        };
    }

    /**
     * The CUDA helpers: three or more operands, and two from PHP 8.5, keep
     * the running result unless the next operand compares beyond it.
     *
     * @param list<float> $values
     */
    private function extremum(string $name, array $values): float
    {
        $pairs = $this->php < 80500 && count($values) === 2;
        $result = array_shift($values) ?? throw new \LogicException('Missing operand');
        foreach ($values as $b) {
            $a = $result;
            $result = match (true) {
                $name === 'min' && $pairs => $a < $b ? $a : $b,
                $name === 'max' && $pairs => $a >= $b ? $a : $b,
                $name === 'min' => $b < $a ? $b : $a,
                default => $b > $a ? $b : $a,
            };
        }
        return $result;
    }
}
