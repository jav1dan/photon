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

final readonly class ExpressionAnalyzer
{
    public function __construct(private string $file)
    {
    }

    public function variable(Expr $node): string
    {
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
            // -PHP_INT_MIN is a float in PHP.
            throw new TypeMismatchException(
                'PHT2003',
                $this->file,
                $expr->getStartLine(),
                'Integer negation can overflow to float; use Photon\\u64\\sub(0, $x) for wrapping negation',
            );
        }
        return $this->expect($expr, $type, ScalarType::Float64);
    }

    /** @param array<string, ScalarType> $scope */
    private function call(Expr\FuncCall $call, array $scope): ScalarType
    {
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
        if ($op instanceof Op\Identical || $op instanceof Op\NotIdentical
            || $op instanceof Op\Equal || $op instanceof Op\NotEqual) {
            $this->expect($op, $left, $right);
            return ScalarType::Boolean;
        }
        if ($op instanceof Op\Smaller || $op instanceof Op\Greater
            || $op instanceof Op\SmallerOrEqual || $op instanceof Op\GreaterOrEqual) {
            $this->expect($op, $left, $right);
            if ($left !== ScalarType::Boolean) {
                return ScalarType::Boolean;
            }
        }
        if ($op instanceof Op\Plus || $op instanceof Op\Minus || $op instanceof Op\Mul || $op instanceof Op\Div) {
            if ($left === ScalarType::Int64 && $right === ScalarType::Int64) {
                // PHP turns an overflowing int result into a float.
                throw new TypeMismatchException(
                    'PHT2003',
                    $this->file,
                    $op->getStartLine(),
                    'Integer ' . $op->getOperatorSigil() . ' can overflow to float; use the wrapping functions '
                        . 'in Photon\\u64, Photon\\u32 or Photon\\u8, or intdiv()',
                );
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
