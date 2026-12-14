<?php

declare(strict_types=1);

namespace Photon\Compiler\Lowering;

use Photon\Compiler\IR;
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
            $expr instanceof Expr\UnaryMinus, $expr instanceof Expr\BooleanNot => new IR\UnaryOperation(
                $at,
                $this->type($expr),
                $expr instanceof Expr\UnaryMinus ? IR\Unary::Negate : IR\Unary::Not,
                $this->lower($expr->expr),
            ),
            $expr instanceof Expr\BinaryOp => $this->binary($expr),
            $expr instanceof Expr\FuncCall => $this->call($expr),
            default => throw new \LogicException('Unexpected expression ' . $expr->getType()),
        };
    }

    public function promote(IR\Expression $value): IR\Expression
    {
        return $value->type === ScalarType::Int64 ? new IR\TypeConversion($value->position, $value) : $value;
    }

    private function binary(Expr\BinaryOp $expr): IR\Expression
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
            return new IR\Comparison($at, $relation, $left, $right);
        }
        return new IR\BinaryOperation(
            $at,
            IR\Arithmetic::from($symbol),
            $this->promote($left),
            $this->promote($right),
        );
    }

    private function call(Expr\FuncCall $expr): IR\FunctionCall
    {
        $name = $expr->getAttribute('photon.builtin');
        if (!is_string($name)) {
            throw new \LogicException('Expected a resolved math function');
        }
        $arguments = [];
        foreach ($expr->getArgs() as $arg) {
            $arguments[] = $this->promote($this->lower($arg->value));
        }
        $type = $expr->getAttribute('photon.type');
        if (!$type instanceof ScalarType) {
            throw new \LogicException('Expected a typed math call');
        }
        return new IR\FunctionCall($this->position($expr), $name, $arguments, $type);
    }
}
