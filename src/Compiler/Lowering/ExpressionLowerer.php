<?php

declare(strict_types=1);

namespace Photon\Compiler\Lowering;

use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Compiler\IR;
use Photon\Compiler\Semantic\IntegerFunctions;
use Photon\Compiler\TypeSystem\ScalarType;
use PhpParser\Node;
use PhpParser\Node\Expr;
use PhpParser\Node\Scalar;

final readonly class ExpressionLowerer
{
    public function __construct(private string $file)
    {
    }

    public function position(Node $node): IR\Position
    {
        return new IR\Position($this->file, $node->getStartLine());
    }

    private function type(Expr $expr): ScalarType
    {
        $type = $expr->getAttribute('photon.type');
        if (!$type instanceof ScalarType) {
            throw new \LogicException('Missing type on ' . $expr->getType());
        }
        return $type;
    }

    public function variable(Expr $expr): IR\Variable
    {
        if (!$expr instanceof Expr\Variable || !is_string($expr->name)) {
            throw new \LogicException('Expected a validated variable');
        }
        return new IR\Variable($this->position($expr), $this->type($expr), $expr->name);
    }

    public function lower(Expr $expr): IR\Expression
    {
        $at = $this->position($expr);
        return match (true) {
            $expr instanceof Expr\Variable => $this->variable($expr),
            $expr instanceof Scalar\Float_, $expr instanceof Scalar\Int_ => new IR\Constant($at, $expr->value),
            $expr instanceof Expr\ConstFetch => new IR\Constant($at, strtolower((string) $expr->name) === 'true'),
            $expr instanceof Expr\UnaryMinus, $expr instanceof Expr\BooleanNot, $expr instanceof Expr\BitwiseNot
                => new IR\UnaryOperation(
                    $at,
                    $this->type($expr),
                    match (true) {
                        $expr instanceof Expr\UnaryMinus => IR\Unary::Negate,
                        $expr instanceof Expr\BooleanNot => IR\Unary::Not,
                        default => IR\Unary::BitNot,
                    },
                    $this->lower($expr->expr),
                ),
            $expr instanceof Expr\BinaryOp => $this->binary($expr),
            $expr instanceof Expr\FuncCall => $this->call($expr),
            $expr instanceof Expr\ArrayDimFetch => $this->index($expr),
            $expr instanceof Expr\Cast\Double, $expr instanceof Expr\Cast\Int_, $expr instanceof Expr\Cast\Bool_
                => $this->cast($expr, $this->lower($expr->expr)),
            $expr instanceof Expr\Ternary && $expr->if !== null => new IR\Conditional(
                $at,
                $this->type($expr),
                $this->lower($expr->cond),
                $this->lower($expr->if),
                $this->lower($expr->else),
            ),
            default => throw new \LogicException('Unexpected expression ' . $expr->getType()),
        };
    }

    private function cast(Expr\Cast $cast, IR\Expression $value): IR\Expression
    {
        $at = $this->position($cast);
        $target = $this->type($cast);
        if ($value->type === $target) {
            return $value;
        }
        return match ($target) {
            ScalarType::Float64 => $value->type === ScalarType::Int64
                ? new IR\TypeConversion($at, $value)
                : new IR\Conditional($at, ScalarType::Float64, $value, new IR\Constant($at, 1.0), new IR\Constant($at, 0.0)),
            ScalarType::Int64 => $value->type === ScalarType::Float64
                ? new IR\Truncation($at, $value)
                : new IR\Conditional($at, ScalarType::Int64, $value, new IR\Constant($at, 1), new IR\Constant($at, 0)),
            // Zero, including -0.0, is false; NaN is true, as NaN != 0.0.
            ScalarType::Boolean => new IR\Comparison(
                $at,
                IR\Relation::NotEqual,
                $value,
                new IR\Constant($at, $value->type === ScalarType::Float64 ? 0.0 : 0),
            ),
        };
    }

    public function promote(IR\Expression $value): IR\Expression
    {
        return $value->type === ScalarType::Int64 ? new IR\TypeConversion($value->position, $value) : $value;
    }

    public function binary(Expr\BinaryOp $expr): IR\Expression
    {
        $at = $this->position($expr);
        $left = $this->lower($expr->left);
        $right = $this->lower($expr->right);
        $symbol = $expr->getOperatorSigil();
        $logic = IR\Logic::tryFrom($symbol);
        if ($logic !== null) {
            return new IR\LogicalOperation($at, $logic, $left, $right);
        }
        $relation = IR\Relation::tryFrom($symbol);
        if ($relation !== null) {
            if ($left->type !== $right->type) {
                // PHP compares an int with a float as two floats.
                return new IR\Comparison($at, $relation, $this->promote($left), $this->promote($right));
            }
            return new IR\Comparison($at, $relation, $left, $right);
        }
        $operator = IR\Arithmetic::from($symbol);
        if ($operator->isInteger() || $this->type($expr) === ScalarType::Int64) {
            return new IR\BinaryOperation($at, $operator, $left, $right, ScalarType::Int64);
        }
        return new IR\BinaryOperation($at, $operator, $this->promote($left), $this->promote($right));
    }

    private function index(Expr\ArrayDimFetch $expr): IR\Index
    {
        $element = $expr->getAttribute('photon.table');
        if (!$expr->var instanceof Expr\Variable || !is_string($expr->var->name) || $expr->dim === null
            || (!$element instanceof FloatType && !$element instanceof IntegerType)) {
            throw new \LogicException('Expected a validated table read');
        }
        return new IR\Index($this->position($expr), $this->type($expr), $expr->var->name, $this->lower($expr->dim), $element);
    }

    private function call(Expr\FuncCall $expr): IR\FunctionCall|IR\Call
    {
        $helper = $expr->getAttribute('photon.helper');
        if ($helper instanceof \Photon\Compiler\Source\KernelSource) {
            $arguments = [];
            foreach ($expr->getArgs() as $index => $arg) {
                $value = $this->lower($arg->value);
                $parameter = $helper->function->params[$index] ?? null;
                $float = \Photon\Compiler\TypeSystem\TypeAnalyzer::parameterType($parameter?->type) === ScalarType::Float64;
                $arguments[] = $float ? $this->promote($value) : $value;
            }
            return new IR\Call($this->position($expr), $this->type($expr), (string) $helper->function->namespacedName, $arguments);
        }
        $name = $expr->getAttribute('photon.builtin');
        if (!is_string($name)) {
            throw new \LogicException('Expected a resolved math function');
        }
        $integer = isset(IntegerFunctions::SIGNATURES[$name]);
        $arguments = [];
        foreach ($expr->getArgs() as $arg) {
            $value = $this->lower($arg->value);
            $arguments[] = $integer ? $value : $this->promote($value);
        }
        $type = $expr->getAttribute('photon.type');
        if (!$type instanceof ScalarType) {
            throw new \LogicException('Expected a typed math call');
        }
        return new IR\FunctionCall($this->position($expr), $name, $arguments, $type);
    }
}
