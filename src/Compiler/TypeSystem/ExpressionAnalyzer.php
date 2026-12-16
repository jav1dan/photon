<?php

declare(strict_types=1);

namespace Photon\Compiler\TypeSystem;

use PhpParser\Node;
use PhpParser\Node\Expr;
use PhpParser\Node\Expr\BinaryOp as Op;
use PhpParser\Node\Scalar;
use Photon\Compiler\Semantic\IntegerFunctions;
use Photon\Compiler\Semantic\MathFunctions;
use Photon\Exception\SemanticException;
use Photon\Exception\TypeMismatchException;
use Photon\Exception\UnsupportedSyntaxException;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;

final readonly class ExpressionAnalyzer
{
    /**
     * @param array<string, FloatType|IntegerType> $tables Element types of #[Table] parameters.
     * @param (\Closure(\Photon\Compiler\Source\KernelSource): array{list<ScalarType>, ScalarType})|null $helpers
     *        Type-checks a called user function once and returns its parameter and return types.
     */
    public function __construct(private string $file, private array $tables = [], private ?\Closure $helpers = null)
    {
    }

    public function variable(Expr $node): string
    {
        if ($node instanceof Expr\Variable && is_string($node->name) && isset($this->tables[$node->name])) {
            throw new UnsupportedSyntaxException('PHT1004', $this->file, $node->getStartLine(), 'A #[Table] parameter can only be read as $' . $node->name . '[$index]');
        }
        if (!$node instanceof Expr\Variable || !is_string($node->name)
            || in_array($node->name, ['GLOBALS', '_ENV', '_GET', '_POST', '_REQUEST', '_SERVER',
                '_COOKIE', '_FILES', '_SESSION', 'this'], true)) {
            throw new UnsupportedSyntaxException('PHT1004', $this->file, $node->getStartLine(), 'Expected a local variable');
        }
        return $node->name;
    }

    /** @param array<string, ScalarType> $scope */
    public function infer(Expr $expr, array $scope): ScalarType
    {
        $type = match (true) {
            $expr instanceof Scalar\Float_ => ScalarType::Float64,
            $expr instanceof Scalar\Int_ => ScalarType::Int64,
            $expr instanceof Expr\Variable => $scope[$this->variable($expr)] ?? throw new SemanticException(
                'PHT2002',
                $this->file,
                $expr->getStartLine(),
                'Variable may be uninitialized: $' . $this->variable($expr)
            ),
            $expr instanceof Expr\ConstFetch && in_array(strtolower((string) $expr->name), ['true', 'false'], true)
                => ScalarType::Boolean,
            $expr instanceof Expr\BooleanNot => $this->expect($expr, $this->infer($expr->expr, $scope), ScalarType::Boolean),
            $expr instanceof Expr\UnaryMinus => $this->negate($expr, $this->infer($expr->expr, $scope)),
            $expr instanceof Expr\BitwiseNot => $this->expect($expr, $this->infer($expr->expr, $scope), ScalarType::Int64),
            $expr instanceof Expr\BinaryOp => $this->binary(
                $expr,
                $this->infer($expr->left, $scope),
                $this->infer($expr->right, $scope)
            ),
            $expr instanceof Expr\FuncCall => $this->call($expr, $scope),
            $expr instanceof Expr\ArrayDimFetch => $this->index($expr, $scope),
            $expr instanceof Expr\Ternary => $this->ternary($expr, $scope),
            // PHP converts any scalar; the operand only needs a type.
            $expr instanceof Expr\Cast\Double => $this->cast($expr, $scope, ScalarType::Float64),
            $expr instanceof Expr\Cast\Int_ => $this->cast($expr, $scope, ScalarType::Int64),
            $expr instanceof Expr\Cast\Bool_ => $this->cast($expr, $scope, ScalarType::Boolean),
            default => throw new UnsupportedSyntaxException(
                'PHT1004',
                $this->file,
                $expr->getStartLine(),
                'Unsupported expression ' . $expr->getType()
            ),
        };
        $expr->setAttribute('photon.type', $type);
        return $type;
    }

    /** @param array<string, ScalarType> $scope */
    private function cast(Expr\Cast $cast, array $scope, ScalarType $type): ScalarType
    {
        $this->infer($cast->expr, $scope);
        return $type;
    }

    /** @param array<string, ScalarType> $scope */
    private function ternary(Expr\Ternary $expr, array $scope): ScalarType
    {
        if ($expr->if === null) {
            throw new UnsupportedSyntaxException('PHT1004', $this->file, $expr->getStartLine(), 'Unsupported short ternary ?:; write $a ? $a : $b with a bool condition');
        }
        $this->expect($expr->cond, $this->infer($expr->cond, $scope), ScalarType::Boolean);
        $then = $this->infer($expr->if, $scope);
        $else = $this->infer($expr->else, $scope);
        if ($then !== $else) {
            // PHP returns the selected operand unchanged, so the type would depend on the condition.
            throw new TypeMismatchException('PHT2003', $this->file, $expr->getStartLine(), "Expected ternary operands of one type, got $then->name and $else->name");
        }
        return $then;
    }

    /** @param array<string, ScalarType> $scope */
    private function index(Expr\ArrayDimFetch $fetch, array $scope): ScalarType
    {
        $table = $fetch->var;
        if (!$table instanceof Expr\Variable || !is_string($table->name) || !isset($this->tables[$table->name])) {
            throw new UnsupportedSyntaxException('PHT1004', $this->file, $fetch->getStartLine(), 'Only #[Table] parameters can be indexed');
        }
        if ($fetch->dim === null) {
            throw new UnsupportedSyntaxException('PHT1004', $this->file, $fetch->getStartLine(), 'Expected a table index');
        }
        if ($this->infer($fetch->dim, $scope) !== ScalarType::Int64) {
            throw new TypeMismatchException('PHT2003', $this->file, $fetch->getStartLine(), 'Expected an int table index');
        }
        $element = $this->tables[$table->name];
        $fetch->setAttribute('photon.table', $element);
        return $element instanceof IntegerType ? ScalarType::Int64 : ScalarType::Float64;
    }

    public function expect(Node $node, ScalarType $actual, ScalarType $expected): ScalarType
    {
        if ($actual !== $expected) {
            throw new TypeMismatchException(
                'PHT2003',
                $this->file,
                $node->getStartLine(),
                "Expected $expected->name, got $actual->name"
            );
        }
        return $actual;
    }

    private function negate(Expr\UnaryMinus $expr, ScalarType $type): ScalarType
    {
        if ($expr->expr instanceof Scalar\Int_) {
            return ScalarType::Int64;
        }
        if ($type === ScalarType::Int64) {
            // The range analysis proves that the operand is not PHP_INT_MIN.
            return ScalarType::Int64;
        }
        return $this->expect($expr, $type, ScalarType::Float64);
    }

    /** @param array<string, ScalarType> $scope */
    private function call(Expr\FuncCall $call, array $scope): ScalarType
    {
        $helper = $call->getAttribute('photon.helper');
        if ($helper instanceof \Photon\Compiler\Source\KernelSource && $this->helpers !== null) {
            [$parameters, $result] = ($this->helpers)($helper);
            foreach ($call->getArgs() as $index => $arg) {
                $type = $this->infer($arg->value, $scope);
                // PHP converts an int argument for a float parameter.
                if ($type !== $parameters[$index] && !($type === ScalarType::Int64 && $parameters[$index] === ScalarType::Float64)) {
                    throw new TypeMismatchException(
                        'PHT2003',
                        $this->file,
                        $arg->getStartLine(),
                        'Argument ' . ($index + 1) . ' of ' . $helper->function->namespacedName . " expects {$parameters[$index]->name}, got $type->name",
                    );
                }
            }
            return $result;
        }
        $name = $call->getAttribute('photon.builtin');
        if (is_string($name) && isset(IntegerFunctions::SIGNATURES[$name])) {
            [$parameters, $result] = IntegerFunctions::SIGNATURES[$name];
            foreach ($call->getArgs() as $index => $arg) {
                $this->expect($arg, $this->infer($arg->value, $scope), $parameters[$index]);
            }
            return $result;
        }
        $any = false;
        $all = true;
        foreach ($call->getArgs() as $arg) {
            $type = $this->infer($arg->value, $scope);
            if ($type === ScalarType::Boolean) {
                throw new TypeMismatchException('PHT2003', $this->file, $arg->getStartLine(), 'Expected numeric argument');
            }
            $any = $any || $type === ScalarType::Float64;
            $all = $all && $type === ScalarType::Float64;
        }
        if (!$any && in_array($name, MathFunctions::FLOAT_OPERAND, true)) {
            throw new TypeMismatchException('PHT2003', $this->file, $call->getStartLine(), 'Expected a float operand');
        }
        if (!$all && in_array($name, MathFunctions::FLOAT_OPERANDS, true)) {
            throw new TypeMismatchException('PHT2003', $this->file, $call->getStartLine(), 'Expected float operands');
        }
        return in_array($name, MathFunctions::PREDICATES, true) ? ScalarType::Boolean : ScalarType::Float64;
    }

    private function binary(Expr\BinaryOp $op, ScalarType $left, ScalarType $right): ScalarType
    {
        if ($op instanceof Op\BooleanAnd || $op instanceof Op\BooleanOr) {
            $this->expect($op->left, $left, ScalarType::Boolean);
            return $this->expect($op->right, $right, ScalarType::Boolean);
        }
        $numeric = [ScalarType::Int64, ScalarType::Float64];
        $mixed = $left !== $right && in_array($left, $numeric, true) && in_array($right, $numeric, true);
        if ($op instanceof Op\Identical || $op instanceof Op\NotIdentical) {
            if ($mixed) {
                throw new TypeMismatchException(
                    'PHT2003',
                    $this->file,
                    $op->getStartLine(),
                    'An int is never identical to a float in PHP; use == or != to compare their values',
                );
            }
            $this->expect($op, $left, $right);
            return ScalarType::Boolean;
        }
        if ($op instanceof Op\Equal || $op instanceof Op\NotEqual) {
            // PHP converts the int to a float and compares the floats.
            if (!$mixed) {
                $this->expect($op, $left, $right);
            }
            return ScalarType::Boolean;
        }
        if ($op instanceof Op\Smaller || $op instanceof Op\Greater
            || $op instanceof Op\SmallerOrEqual || $op instanceof Op\GreaterOrEqual) {
            if ($mixed) {
                return ScalarType::Boolean;
            }
            $this->expect($op, $left, $right);
            if ($left !== ScalarType::Boolean) {
                return ScalarType::Boolean;
            }
        }
        if ($op instanceof Op\Plus || $op instanceof Op\Minus || $op instanceof Op\Mul || $op instanceof Op\Div) {
            if ($left === ScalarType::Int64 && $right === ScalarType::Int64) {
                if ($op instanceof Op\Div) {
                    // PHP returns a float unless the division is exact.
                    throw new TypeMismatchException('PHT2003', $this->file, $op->getStartLine(), 'Integer / returns a float in PHP; use intdiv()');
                }
                // The range analysis proves that the result stays an int.
                return ScalarType::Int64;
            }
            if ($left === ScalarType::Boolean || $right === ScalarType::Boolean) {
                throw new TypeMismatchException('PHT2003', $this->file, $op->getStartLine(), 'Expected Float64 arithmetic');
            }
            return ScalarType::Float64;
        }
        if ($op instanceof Op\BitwiseAnd || $op instanceof Op\BitwiseOr || $op instanceof Op\BitwiseXor
            || $op instanceof Op\ShiftLeft || $op instanceof Op\ShiftRight || $op instanceof Op\Mod) {
            $this->expect($op->left, $left, ScalarType::Int64);
            return $this->expect($op->right, $right, ScalarType::Int64);
        }
        throw new UnsupportedSyntaxException('PHT1004', $this->file, $op->getStartLine(), 'Unsupported ' . $op->getType());
    }
}
